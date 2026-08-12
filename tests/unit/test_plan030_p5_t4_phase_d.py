"""CPU-only unit tests for the P5-T4 Phase D adapter (exact manifest, runtime gate, env pins)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import phase6.art.minloop_launcher as minloop
import phase6.art.train_grpo as train_grpo
import phase6.plan030_p5_t4_phase_d as phase_d
import pytest
from phase6.art.scenario_sampler import natural_cyclic_select
from phase6.art.tier0_stability import LRScheduleConfig, compute_learning_rate
from phase6.plan030_p5_t4_contract import KL_PENALTY_COEF, LR_END, LR_START

REPO = Path(__file__).resolve().parents[2]

FULL_ENV = {
    "REWARD_FORMULA_VERSION": "phase6_reward_v3_terminal_gated_outcome",
    "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": phase_d.T4_PHASE_D_V3_RUNTIME_TOKEN,
    "REWARD_V3_BINDING_ID": phase_d.REWARD_BINDING_ID,
    "REWARD_V3_CONFIG_SHA256": phase_d.REWARD_CONFIG_SHA256,
    "REWARD_V3_FREEZE_SHA256": "",
    "EXACT_CANDIDATE_MANIFEST_SHA256": phase_d.PHASE_D_MANIFEST_SHA256,
    "EXACT_CANDIDATE_MANIFEST_PATH": "/tmp/phase_d_exact_manifest.jsonl",
    "EXACT_MANIFEST_MODE": phase_d.EXACT_MANIFEST_MODE,
    "EXACT_FORMAL_SCHEDULE_SHA256": phase_d.PHASE_D_SCHEDULE_SHA256,
    "EXACT_FORMAL_SCHEDULE_PATH": "phase6/data/plan030_p5_t4_schedule_v1/schedule_groups.jsonl",
}


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> dict:
    out = tmp_path_factory.mktemp("phase_d_manifest")
    return phase_d.build_phase_d_manifest(out)


# ---------------------------------------------------------------------------
# Manifest build / load (frozen surface)
# ---------------------------------------------------------------------------


def test_build_manifest_shape(built: dict) -> None:
    assert built["freeze_id"] == "p5-t4-phase-d-manifest-v1"
    assert built["steps"] == phase_d.PHASE_D_STEPS
    assert built["groups_per_step"] == phase_d.PHASE_D_GROUPS_PER_STEP
    assert built["group_size_k"] == phase_d.PHASE_D_GROUP_SIZE_K
    assert built["total_groups"] == 80
    assert built["total_rollouts"] == 640
    assert built["manifest_sha256"] == phase_d.PHASE_D_MANIFEST_SHA256
    assert built["schedule_sha256"] == phase_d.PHASE_D_SCHEDULE_SHA256
    assert built["binding_id"] == phase_d.REWARD_BINDING_ID
    assert built["role_counts"] == {"breadth_bridge": 20, "finish_anchor": 20, "rare_action_core": 40}


def test_build_manifest_deterministic(tmp_path: Path) -> None:
    first = phase_d.build_phase_d_manifest(tmp_path / "a")
    second = phase_d.build_phase_d_manifest(tmp_path / "b")
    assert first["manifest_sha256"] == second["manifest_sha256"] == phase_d.PHASE_D_MANIFEST_SHA256


def test_load_scenarios_order_maps_step_to_schedule(built: dict) -> None:
    loaded = phase_d.load_t4_phase_d_scenarios(Path(built["manifest_path"]))
    assert len(loaded.scenarios) == 80
    assert loaded.manifest_sha256 == phase_d.PHASE_D_MANIFEST_SHA256
    assert loaded.train_steps == 10 and loaded.groups_per_step == 8 and loaded.group_size_k == 8
    # historical cyclic sampler: ART step N consumes manifest rows [N*8 .. N*8+7]
    for step in range(10):
        batch = natural_cyclic_select(
            loaded.scenarios, step=step, groups_per_step=8
        )
        assert len(batch) == 8
        assert len({s.task_id for s in batch}) == 8  # no dup within a step
        assert all(s.task_id for s in batch)
        assert all(("phase_d_step" not in s.task) for s in batch)  # audit fields not in payload
    # frozen schedule may legitimately repeat a task across steps (global caps)
    assert len({s.task_id for s in loaded.scenarios}) >= 78


def test_load_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(phase_d.P5T4PhaseDError):
        phase_d.load_t4_phase_d_scenarios(tmp_path / "nope.jsonl")


def test_load_rejects_tampered_manifest(built: dict, tmp_path: Path) -> None:
    src = Path(built["manifest_path"])
    tampered = tmp_path / "tampered.jsonl"
    tampered.write_text(src.read_text(encoding="utf-8").replace(
        '"split":"train"', '"split":"dev"', 1
    ), encoding="utf-8")
    with pytest.raises(phase_d.P5T4PhaseDError):
        phase_d.load_t4_phase_d_scenarios(tampered)


# ---------------------------------------------------------------------------
# Runtime gate (CPU mirror) + minloop integration
# ---------------------------------------------------------------------------


def test_gate_passes_with_full_env() -> None:
    report = phase_d.verify_phase_d_runtime_gate(FULL_ENV)
    assert report["status"] == "PASS"
    assert report["mode"] == "t4_phase_d"


@pytest.mark.parametrize(
    "mutation",
    [
        {"EXACT_MANIFEST_MODE": "smoke"},
        {"PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": "sr6-c0-range80-10step-mechanical-smoke-v1"},
        {"PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION": ""},
        {"REWARD_V3_BINDING_ID": "sr6-fake-binding"},
        {"REWARD_V3_CONFIG_SHA256": "0" * 64},
        {"EXACT_CANDIDATE_MANIFEST_SHA256": "0" * 64},
        {"EXACT_CANDIDATE_MANIFEST_PATH": ""},
        {"EXACT_FORMAL_SCHEDULE_SHA256": "0" * 64},
        {"REWARD_FORMULA_VERSION": "phase5_reward_v1"},
    ],
)
def test_gate_refuses_each_mutation(mutation: dict[str, str]) -> None:
    env = dict(FULL_ENV)
    env.update(mutation)
    with pytest.raises(phase_d.P5T4PhaseDError):
        phase_d.verify_phase_d_runtime_gate(env)


def test_minloop_gate_t4_surface_accepted(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in FULL_ENV.items():
        monkeypatch.setenv(key, value)
    binding, binding_id = minloop._assert_v3_runtime_gate()
    assert binding_id == phase_d.REWARD_BINDING_ID
    assert binding is not None and binding.binding_id == phase_d.REWARD_BINDING_ID


def test_minloop_gate_refuses_sr6_token_on_t4_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    for key, value in FULL_ENV.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv(
        "PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION", "sr6-c0-range80-10step-mechanical-smoke-v1"
    )
    with pytest.raises(RuntimeError):
        minloop._assert_v3_runtime_gate()


def test_minloop_gate_unchanged_without_v3_formula(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("REWARD_FORMULA_VERSION", raising=False)
    monkeypatch.delenv("PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION", raising=False)
    assert minloop._assert_v3_runtime_gate() == (None, None)


# ---------------------------------------------------------------------------
# Absolute-step LR (P0 gap 4: never decay cosine across local TRAIN_STEPS=10)
# ---------------------------------------------------------------------------


class _T4Cfg:
    exact_manifest_mode = "t4_phase_d"
    train_steps = 10
    learning_rate = 1e-5
    lr_schedule = "cosine_decay"
    lr_start = 1e-5
    lr_end = 3e-6


class _LegacyCfg(_T4Cfg):
    exact_manifest_mode = "smoke"


def test_absolute_lr_step10_is_flat_not_3e6() -> None:
    lr_cfg = LRScheduleConfig(schedule="cosine_decay", base_lr=1e-5, start_lr=1e-5, end_lr=3e-6)
    legacy = compute_learning_rate(lr_cfg, step=9, train_steps=10)
    assert legacy == pytest.approx(LR_END)  # the bug the expert flagged
    absolute = train_grpo._absolute_step_lr(
        _T4Cfg(), lr_config=lr_cfg, step=9, default_lr=legacy
    )
    assert absolute == pytest.approx(9.994382985774175e-06)
    assert absolute > 9.99e-6  # step 10 stays essentially at LR_START


def test_absolute_lr_preserves_legacy_surfaces() -> None:
    lr_cfg = LRScheduleConfig(schedule="cosine_decay", base_lr=1e-5, start_lr=1e-5, end_lr=3e-6)
    legacy = compute_learning_rate(lr_cfg, step=4, train_steps=10)
    assert train_grpo._absolute_step_lr(
        _LegacyCfg(), lr_config=lr_cfg, step=4, default_lr=legacy
    ) == pytest.approx(legacy)


# ---------------------------------------------------------------------------
# Env skeleton pins (expert consult §5 + §4.2)
# ---------------------------------------------------------------------------


def test_env_block_expert_pins() -> None:
    env = phase_d.phase_d_env()
    pins = {
        "TRAIN_STEPS": "10",
        "GROUPS_PER_STEP": "8",
        "GROUP_SIZE_K": "8",
        "DEDICATED": "1",
        "SIM_GPU_ID": "0",
        "SIM_GPU_UTIL": "0.30",
        "SIM_MAX_MODEL_LEN": "8192",
        "NLI_DEVICE": "cpu",
        "START_NLI_SERVICE": "1",
        "ART_ROLLOUT_WEIGHTS_MODE": "merged",
        "AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON": '{"gpu_memory_utilization":0.70}',
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        "KL_PENALTY_COEF": "0.08",
        "LR_SCHEDULE": "cosine_decay",
        "LR_START": "1e-5",
        "LR_END": "3e-6",
        "SEED": "20260609",
        "AGENT_MAX_CONCURRENT_REQUESTS": "64",
        "MAX_TURNS": "15",
        "EXACT_MANIFEST_MODE": "t4_phase_d",
        "PHASE6_FUSE_PROBE_ENABLED": "0",  # exact 640 budget: probe means pause
        "PHASE6_SKIP_ART_CLOSE_ON_SUCCESS": "1",
    }
    for key, want in pins.items():
        assert env.get(key) == want, f"{key}: got {env.get(key)!r}, want {want!r}"
    assert env["KL_PENALTY_COEF"] == str(KL_PENALTY_COEF)
    assert env["PHASE6_REWARD_V3_RUNTIME_AUTHORIZATION"] == phase_d.T4_PHASE_D_V3_RUNTIME_TOKEN
    # no GPU0 NLI: service device is CPU and SIM owns GPU0
    assert env["NLI_DEVICE"] == "cpu"


def test_env_block_is_shell_sourceable() -> None:
    for key, value in phase_d.phase_d_env().items():
        quoted = phase_d._shell_quote(value)
        assert quoted.startswith("'") and quoted.endswith("'")
        assert "export " not in value
        assert key.isidentifier()


def test_env_block_no_sr6_freeze_required() -> None:
    env = phase_d.phase_d_env()
    assert "REWARD_V3_FREEZE_SHA256" not in env  # T4 surface has no SR6 freeze


# ---------------------------------------------------------------------------
# CLI surface
# ---------------------------------------------------------------------------


def test_cli_print_env_and_gate(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert phase_d.main(["print-env"]) == 0
    out = capsys.readouterr().out
    assert "export TRAIN_STEPS='10'" in out
    assert "export ART_ROLLOUT_WEIGHTS_MODE='merged'" in out

    env_file = tmp_path / "phase_d.env"
    env_file.write_text("\n".join(f"{k}={v}" for k, v in FULL_ENV.items()) + "\n")
    assert phase_d.main(["verify-gate", "--env-file", str(env_file)]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "PASS"


def test_contract_pins_match_phase_d() -> None:
    import phase6.plan030_p5_t4_contract as contract

    assert contract.K == 8
    assert contract.GROUPS_PER_STEP == 8
    assert phase_d.PHASE_D_STEPS == 10
    assert phase_d.PHASE_D_ROLLOUTS == 640
    # env name is singular (runtime) vs contract constant plural (source pin)
    assert contract.ART_ROLLOUTS_WEIGHTS_MODE == "merged"
    assert phase_d.phase_d_env()["ART_ROLLOUT_WEIGHTS_MODE"] == "merged"
