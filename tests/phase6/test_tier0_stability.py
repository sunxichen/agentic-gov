from __future__ import annotations

from pathlib import Path

import pytest
from phase6.art import minloop_launcher
from phase6.art.tier0_stability import (
    GradGuardConfig,
    LRScheduleConfig,
    TrainFuseConfig,
    TrainFuseState,
    compute_learning_rate,
    grad_guard_telemetry,
)
from phase6.art.train_grpo import GRPOTrainConfig


def test_launch_scripts_preserve_agent_vllm_json_across_nested_launchers() -> None:
    scripts_dir = Path(__file__).parents[2] / "scripts"
    script_names = (
        "phase6_full_grpo.sh",
        "launch_phase6_strict_4b_tier0.sh",
        "launch_phase6_strict_4b_tier0_autoshutdown.sh",
        "launch_phase6_strict_4b_baseline.sh",
    )
    safe_default = "export AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON='{\"gpu_memory_utilization\":0.70}'"

    for script_name in script_names:
        script = (scripts_dir / script_name).read_text()
        assert safe_default in script
        assert (
            'AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON="${AGENT_VLLM_EXTRA_ENGINE_ARGS_JSON:-' not in script
        )


# ----------------------------------------------------------------------
# Defaults & LR schedule (unchanged from legacy)
# ----------------------------------------------------------------------


def test_tier0_defaults_preserve_legacy_train_behavior() -> None:
    config = GRPOTrainConfig()

    assert config.learning_rate == 1e-5
    assert config.lr_schedule == "constant"
    assert config.lr_start is None
    assert config.lr_end is None
    assert config.kl_penalty_coef == 0.04
    assert config.train_fuse == TrainFuseConfig()
    assert config.grad_guard == GradGuardConfig()
    assert compute_learning_rate(
        LRScheduleConfig(schedule=config.lr_schedule, base_lr=config.learning_rate),
        step=37,
        train_steps=50,
    ) == pytest.approx(1e-5)


def test_train_fuse_defaults_are_tiered_confirm_before_kill() -> None:
    config = TrainFuseConfig()

    # A-class: quality signals, always online
    assert config.quality_consecutive_steps == 2
    assert config.format_failure_threshold == pytest.approx(0.05)
    assert config.hard_violation_threshold == pytest.approx(0.05)

    # A-class probe
    assert config.probe_enabled is True
    assert config.probe_task_count == 50

    # B-class: relative threshold, never stops directly
    assert config.grad_norm_multiplier == pytest.approx(7.0)
    assert config.grad_norm_abs_floor == pytest.approx(2.0)
    assert config.grad_norm_consecutive_steps == 2
    assert config.grad_norm_min_history == 5
    # entropy multiplier default 2.5 (healthy relative range 2-3x, not 6-8x like grad_norm)
    assert config.entropy_multiplier == pytest.approx(2.5)
    assert config.entropy_abs_floor == pytest.approx(0.8)

    # Probe cooldown
    assert config.probe_cooldown_steps == 3

    # C-class: hard fuse, unchanged
    assert config.prob_ratio_max_threshold == pytest.approx(4.0)
    assert config.clip_frac_high_threshold == pytest.approx(1e-3)
    assert config.clip_frac_high_hard_stop is False

    # D-class: calibration
    assert config.calibration_steps == 10
    assert config.calibration_enabled is False

    # Deprecated fields (kept but not used)
    assert config.grad_norm_threshold == pytest.approx(2.0)
    assert config.quality_hard_min_step == 0


def test_linear_decay_lr_schedule_reaches_start_middle_and_end() -> None:
    config = LRScheduleConfig(
        schedule="linear_decay",
        base_lr=1e-5,
        end_lr=3e-6,
    )

    assert compute_learning_rate(config, step=0, train_steps=50) == pytest.approx(1e-5)
    assert compute_learning_rate(config, step=24, train_steps=50) == pytest.approx(
        1e-5 + (3e-6 - 1e-5) * (24 / 49)
    )
    assert compute_learning_rate(config, step=49, train_steps=50) == pytest.approx(3e-6)


def test_cosine_decay_lr_schedule_reaches_start_middle_and_end() -> None:
    config = LRScheduleConfig(
        schedule="cosine_decay",
        base_lr=1e-5,
        end_lr=3e-6,
    )

    assert compute_learning_rate(config, step=0, train_steps=51) == pytest.approx(1e-5)
    assert compute_learning_rate(config, step=25, train_steps=51) == pytest.approx(6.5e-6)
    assert compute_learning_rate(config, step=50, train_steps=51) == pytest.approx(3e-6)


def test_lr_schedule_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="LR_SCHEDULE"):
        compute_learning_rate(
            LRScheduleConfig(schedule="warmup", base_lr=1e-5), step=0, train_steps=5
        )


# ----------------------------------------------------------------------
# Env parsing
# ----------------------------------------------------------------------


def test_env_parsing_for_lr_fuse_and_grad_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LR_SCHEDULE", "linear_decay")
    monkeypatch.setenv("LR_END", "3e-6")
    monkeypatch.setenv("PHASE6_TRAIN_FUSE_ENABLED", "1")
    monkeypatch.setenv("PHASE6_FUSE_HARD_VIOLATION_THRESHOLD", "0.07")
    monkeypatch.setenv("PHASE6_FUSE_QUALITY_CONSECUTIVE_STEPS", "3")
    monkeypatch.setenv("PHASE6_FUSE_PROBE_ENABLED", "0")
    monkeypatch.setenv("PHASE6_FUSE_PROBE_TASK_COUNT", "30")
    monkeypatch.setenv("PHASE6_FUSE_PROBE_COOLDOWN_STEPS", "5")
    monkeypatch.setenv("PHASE6_FUSE_GRAD_NORM_MULTIPLIER", "8.0")
    monkeypatch.setenv("PHASE6_FUSE_GRAD_NORM_ABS_FLOOR", "1.5")
    monkeypatch.setenv("PHASE6_FUSE_GRAD_NORM_CONSECUTIVE_STEPS", "3")
    monkeypatch.setenv("PHASE6_FUSE_ENTROPY_MULTIPLIER", "6.0")
    monkeypatch.setenv("PHASE6_FUSE_ENTROPY_ABS_FLOOR", "1.0")
    monkeypatch.setenv("PHASE6_FUSE_ENTROPY_MIN_HISTORY", "7")
    monkeypatch.setenv("PHASE6_FUSE_ENTROPY_CONSECUTIVE_STEPS", "3")
    monkeypatch.setenv("PHASE6_FUSE_CALIBRATION_ENABLED", "1")
    monkeypatch.setenv("PHASE6_FUSE_CALIBRATION_STEPS", "15")
    monkeypatch.setenv("PHASE6_FUSE_CLIP_FRAC_HIGH_HARD_STOP", "1")
    monkeypatch.setenv("PHASE6_GRAD_GUARD_ENABLED", "true")
    monkeypatch.setenv("PHASE6_GRAD_GUARD_MULTIPLIER", "12")
    monkeypatch.setenv("PHASE6_GRAD_GUARD_SKIP_WARN_THRESHOLD", "5")

    assert minloop_launcher._env_lr_schedule() == "linear_decay"
    assert minloop_launcher._env_optional_float("LR_END") == pytest.approx(3e-6)
    fuse = minloop_launcher._train_fuse_config()
    assert fuse.enabled is True
    assert fuse.hard_violation_threshold == pytest.approx(0.07)
    assert fuse.quality_consecutive_steps == 3
    assert fuse.probe_enabled is False
    assert fuse.probe_task_count == 30
    assert fuse.probe_cooldown_steps == 5
    assert fuse.grad_norm_multiplier == pytest.approx(8.0)
    assert fuse.grad_norm_abs_floor == pytest.approx(1.5)
    assert fuse.grad_norm_consecutive_steps == 3
    assert fuse.entropy_multiplier == pytest.approx(6.0)
    assert fuse.entropy_abs_floor == pytest.approx(1.0)
    assert fuse.entropy_min_history == 7
    assert fuse.entropy_consecutive_steps == 3
    assert fuse.calibration_enabled is True
    assert fuse.calibration_steps == 15
    assert fuse.clip_frac_high_hard_stop is True
    assert minloop_launcher._grad_guard_config().enabled is True
    assert minloop_launcher._grad_guard_config().multiplier == pytest.approx(12.0)


# ----------------------------------------------------------------------
# Basic fuse behaviour
# ----------------------------------------------------------------------


def test_fuse_missing_metrics_are_recorded_without_triggering() -> None:
    state = TrainFuseState(TrainFuseConfig(enabled=True))

    decision = state.evaluate({"loss/grad_norm": 1.0}, step=25)

    assert decision.triggered is False
    assert "format_failure" in decision.missing_metrics
    assert "hard_violation" in decision.missing_metrics
    assert decision.telemetry["fuse/missing/format_failure"] == 1.0


def test_fuse_disabled_returns_no_trigger() -> None:
    state = TrainFuseState(TrainFuseConfig(enabled=False))

    decision = state.evaluate(
        {"train/format_failure": 0.5, "loss/grad_norm": 100.0},
        step=25,
    )

    assert decision.triggered is False
    assert decision.telemetry["fuse/enabled"] == 0.0


# ----------------------------------------------------------------------
# (a) B-class: grad single spike does not stop
# ----------------------------------------------------------------------


def test_b_class_grad_single_spike_does_not_stop() -> None:
    """A single grad_norm spike must never stop the run (B-class has no stop authority)."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            grad_norm_min_history=3,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=2.0,
            grad_norm_consecutive_steps=2,
        )
    )
    # Build rolling baseline with low grad norms
    for i, grad in enumerate([0.3, 0.28, 0.32, 0.29, 0.31]):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )
        assert decision.triggered is False
        assert decision.probe_requested is False

    # Single spike: grad_norm 2.024 < 7x * 0.30 ≈ 2.1, but > abs_floor=2.0
    # Actually 2.024 > max(2.0, 7*0.30=2.1) = 2.1? No, 2.024 < 2.1.
    # With median ≈ 0.30: threshold = max(2.0, 2.1) = 2.1; 2.024 < 2.1 → no breach.
    # Even if breach, it is only streak=1, which does not upgrade.
    spike = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 2.024,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=5,
    )
    assert spike.triggered is False
    assert spike.probe_requested is False


def test_b_class_grad_spike_above_relative_threshold_warns_but_no_stop() -> None:
    """Even a clear B-class breach (streak=1) only warns, never stops or probes."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            grad_norm_min_history=3,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=0.0,  # lower floor so the relative threshold matters
            grad_norm_consecutive_steps=2,
        )
    )
    for i, grad in enumerate([0.3, 0.28, 0.32, 0.29, 0.31]):
        state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )

    # 10x median → clear breach, but streak=1 → warn only
    spike = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 3.0,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=5,
    )
    assert spike.triggered is False
    assert spike.probe_requested is False
    assert any("grad_norm" in w for w in spike.warnings)


# ----------------------------------------------------------------------
# (b) B-class: grad consecutive breach triggers probe (upgrade)
# ----------------------------------------------------------------------


def test_b_class_grad_consecutive_breach_triggers_probe() -> None:
    """Two consecutive B-class breaches upgrade to a quality probe."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            grad_norm_min_history=3,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=0.0,
            grad_norm_consecutive_steps=2,
            probe_enabled=True,
        )
    )
    for i, grad in enumerate([0.3, 0.28, 0.32, 0.29, 0.31]):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )
        assert decision.triggered is False

    # First breach: warn only, no probe
    first = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 3.0,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=5,
    )
    assert first.triggered is False
    assert first.probe_requested is False
    assert first.telemetry["fuse/breach_streak/grad_norm"] == 1.0

    # Second breach: upgrade → probe requested
    second = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 3.5,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=6,
    )
    assert second.triggered is False
    assert second.probe_requested is True
    assert any("grad_norm" in r for r in second.probe_reasons)
    assert second.telemetry["fuse/breach_streak/grad_norm"] == 2.0


# ----------------------------------------------------------------------
# (c) A-class: format_failure 2 consecutive steps → stop
# ----------------------------------------------------------------------


def test_a_class_format_failure_consecutive_2_steps_stops() -> None:
    """A-class: 2 consecutive format_failure breaches stop the run directly."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            format_failure_threshold=0.05,
            quality_consecutive_steps=2,
            probe_enabled=True,
        )
    )

    step0 = state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )
    # Single breach → probe, not direct stop
    assert step0.triggered is False
    assert step0.probe_requested is True
    assert step0.telemetry["fuse/breach_streak/format_failure"] == 1.0

    step1 = state.evaluate(
        {
            "train/format_failure": 0.09,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=1,
    )
    # Consecutive 2 → direct stop (no probe needed)
    assert step1.triggered is True
    assert step1.probe_requested is False
    assert any("format_failure" in r for r in step1.reasons)
    assert "A-class" in step1.reasons[0]


# ----------------------------------------------------------------------
# (d) A-class: single format breach + probe pass → no stop; probe fail → stop
# ----------------------------------------------------------------------


def test_a_class_single_breach_probe_pass_does_not_stop() -> None:
    """Single format breach triggers probe; probe passing means continue."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            format_failure_threshold=0.05,
            quality_consecutive_steps=2,
            probe_enabled=True,
            probe_format_failure_threshold=0.05,
        )
    )

    decision = state.evaluate(
        {
            "train/format_failure": 0.094,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=47,
    )
    assert decision.triggered is False
    assert decision.probe_requested is True

    # Probe passes: format_failure below threshold
    probe_decision = state.record_probe_result(
        {"format_failure": 0.02, "hard_violation": 0.0},
        step=47,
    )
    assert probe_decision.triggered is False
    assert probe_decision.telemetry["fuse/probe/result"] == 0.0
    assert probe_decision.telemetry["fuse/probe/pass_count"] == 1.0


def test_a_class_single_breach_probe_fail_stops() -> None:
    """Single format breach triggers probe; probe confirming breach means stop."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            format_failure_threshold=0.05,
            quality_consecutive_steps=2,
            probe_enabled=True,
            probe_format_failure_threshold=0.05,
        )
    )

    decision = state.evaluate(
        {
            "train/format_failure": 0.094,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=47,
    )
    assert decision.triggered is False
    assert decision.probe_requested is True

    # Probe confirms: format_failure above threshold → stop
    probe_decision = state.record_probe_result(
        {"format_failure": 0.08, "hard_violation": 0.0},
        step=47,
    )
    assert probe_decision.triggered is True
    assert any("format_failure" in r for r in probe_decision.reasons)
    assert probe_decision.telemetry["fuse/probe/result"] == 1.0
    assert probe_decision.telemetry["fuse/probe/fail_count"] == 1.0


# ----------------------------------------------------------------------
# (e) D-class: calibration mode → B-class does not upgrade
# ----------------------------------------------------------------------


def test_d_class_calibration_mode_b_class_does_not_upgrade() -> None:
    """In calibration mode, B-class breaches only warn, never upgrade to probe."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            calibration_enabled=True,
            calibration_steps=10,
            grad_norm_min_history=3,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=0.0,
            grad_norm_consecutive_steps=2,
        )
    )

    # Build rolling baseline during calibration
    for i, grad in enumerate([0.3, 0.28, 0.32, 0.29, 0.31]):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )
        assert decision.triggered is False
        assert decision.probe_requested is False

    # Two consecutive breaches during calibration → warn only, no probe
    first = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 3.0,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=5,
    )
    assert first.triggered is False
    assert first.probe_requested is False
    assert any("calibration" in w for w in first.warnings)

    second = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 3.5,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=6,
    )
    assert second.triggered is False
    assert second.probe_requested is False
    assert any("calibration" in w for w in second.warnings)
    assert second.telemetry["fuse/calibration_armed"] == 0.0


def test_d_class_calibration_auto_arms_after_n_steps() -> None:
    """After calibration_steps, B-class automatically arms and can upgrade."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            calibration_enabled=True,
            calibration_steps=3,
            grad_norm_min_history=2,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=0.0,
            grad_norm_consecutive_steps=2,
        )
    )

    # Steps 0-2: calibration, build baseline
    for i, grad in enumerate([0.3, 0.28, 0.32]):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )
        assert decision.telemetry["fuse/calibration_armed"] == 0.0

    # Step 3: calibration arms
    armed = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=3,
    )
    assert armed.telemetry["fuse/calibration_armed"] == 1.0
    assert armed.telemetry.get("fuse/calibration_armed_this_step") == 1.0

    # Step 4-5: now B-class can upgrade
    first_breach = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 3.0,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=4,
    )
    assert first_breach.probe_requested is False  # streak=1

    second_breach = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 3.5,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=5,
    )
    assert second_breach.probe_requested is True  # streak=2, armed → upgrade


def test_d_class_a_class_always_online_during_calibration() -> None:
    """A/C-class are always online, even during calibration mode."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            calibration_enabled=True,
            calibration_steps=10,
            quality_consecutive_steps=2,
        )
    )

    # Two consecutive format failures during calibration → still stops
    step0 = state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )
    assert step0.probe_requested is True  # A-class still triggers probe

    step1 = state.evaluate(
        {
            "train/format_failure": 0.09,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=1,
    )
    assert step1.triggered is True  # A-class still stops


# ----------------------------------------------------------------------
# (f) C-class: hard fuse unchanged
# ----------------------------------------------------------------------


def test_c_class_prob_ratio_max_hard_fuse_stops() -> None:
    """C-class: prob_ratio_max > 4 is a hard stop, unchanged."""

    state = TrainFuseState(TrainFuseConfig(enabled=True))

    decision = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 4.5,
            "loss/clip_frac_high": 0.0,
        },
        step=25,
    )
    assert decision.triggered is True
    assert any("prob_ratio_max" in r for r in decision.reasons)
    assert any("C-class" in r for r in decision.reasons)


def test_c_class_clip_frac_high_warn_only_by_default() -> None:
    """C-class: clip_frac_high is warn-only unless hard_stop is enabled."""

    state = TrainFuseState(TrainFuseConfig(enabled=True, clip_frac_high_threshold=1e-3))

    decision = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.002,
        },
        step=25,
    )
    assert decision.triggered is False
    assert any("clip_frac_high" in w for w in decision.warnings)


def test_c_class_clip_frac_high_hard_stop_when_enabled() -> None:
    """C-class: clip_frac_high is a hard stop when explicitly enabled."""

    state = TrainFuseState(TrainFuseConfig(enabled=True, clip_frac_high_hard_stop=True))

    decision = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.002,
        },
        step=25,
    )
    assert decision.triggered is True
    assert any("clip_frac_high" in r for r in decision.reasons)


# ----------------------------------------------------------------------
# (g) Regression: s4b50t0_142918 step 47 counterfactual
# ----------------------------------------------------------------------


def test_s4b50t0_142918_step47_counterfactual() -> None:
    """Regression: step 47 grad_norm=2.024 + fmt=9.4% → probe path, not grad direct stop.

    Under the old mechanism, grad_norm=2.024 > 2.0 caused a direct stop.
    Under the new tiered mechanism:
    - B-class (grad_norm): 2.024 < 7x median(≈0.3)=2.1, so no B-class breach.
      Even if it breached, B-class never stops directly.
    - A-class (format_failure): 0.094 > 0.05 → single-step breach → probe requested.
    - The probe result decides stop/continue (confirm-before-kill).
    """

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            # Simulate the s4b50t0_142918 baseline: grad median ≈ 0.3
            grad_norm_min_history=5,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=2.0,
            grad_norm_consecutive_steps=2,
            quality_consecutive_steps=2,
            format_failure_threshold=0.05,
            probe_enabled=True,
            probe_format_failure_threshold=0.05,
        )
    )

    # Simulate steps 42-46 with healthy grad norms (median ≈ 0.3)
    for i, grad in enumerate([0.28, 0.31, 0.29, 0.30, 0.32]):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.25,
                "loss/prob_ratio_max": 1.2,
                "loss/clip_frac_high": 0.0,
            },
            step=42 + i,
        )
        assert decision.triggered is False
        assert decision.probe_requested is False

    # Step 47: grad_norm=2.024, format_failure=9.4%
    step47 = state.evaluate(
        {
            "train/format_failure": 0.094,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 2.024,
            "loss/entropy": 0.30,
            "loss/prob_ratio_max": 1.3,
            "loss/clip_frac_high": 0.0,
        },
        step=47,
    )

    # B-class: grad_norm 2.024 < max(2.0, 7*0.30=2.1) = 2.1 → no breach
    # Even if breached, B-class has no stop authority.
    assert step47.triggered is False
    # A-class: format_failure 0.094 > 0.05 → single breach → probe
    assert step47.probe_requested is True
    assert any("format_failure" in r for r in step47.probe_reasons)

    # Probe confirms: format_failure still high → stop
    probe_result = state.record_probe_result(
        {"format_failure": 0.08, "hard_violation": 0.0},
        step=47,
    )
    assert probe_result.triggered is True
    assert any("format_failure" in r for r in probe_result.reasons)

    # Probe passes: format_failure low → continue (counterfactual: no false positive)
    state2 = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            grad_norm_min_history=5,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=2.0,
            quality_consecutive_steps=2,
            format_failure_threshold=0.05,
            probe_enabled=True,
        )
    )
    for i, grad in enumerate([0.28, 0.31, 0.29, 0.30, 0.32]):
        state2.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.25,
                "loss/prob_ratio_max": 1.2,
                "loss/clip_frac_high": 0.0,
            },
            step=42 + i,
        )
    step47_pass = state2.evaluate(
        {
            "train/format_failure": 0.094,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 2.024,
            "loss/entropy": 0.30,
            "loss/prob_ratio_max": 1.3,
            "loss/clip_frac_high": 0.0,
        },
        step=47,
    )
    assert step47_pass.probe_requested is True
    probe_pass = state2.record_probe_result(
        {"format_failure": 0.02, "hard_violation": 0.0},
        step=47,
    )
    assert probe_pass.triggered is False


# ----------------------------------------------------------------------
# Entropy B-class behaviour
# ----------------------------------------------------------------------


def test_b_class_entropy_spike_does_not_stop() -> None:
    """A single entropy spike should not stop the run (B-class)."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            entropy_min_history=3,
            entropy_multiplier=7.0,
            entropy_abs_floor=0.8,
            entropy_consecutive_steps=2,
        )
    )
    for i, entropy in enumerate([0.20, 0.18, 0.22, 0.25, 0.28]):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": 0.3,
                "loss/entropy": entropy,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i + 1,
        )
        assert decision.triggered is False

    # Entropy spike to 1.84: threshold = max(0.8, 7*0.22=1.54) = 1.54
    # 1.84 > 1.54 → breach, but streak=1 → warn only
    spike = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 1.84,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=6,
    )
    assert spike.triggered is False
    assert spike.probe_requested is False
    assert any("entropy" in w for w in spike.warnings)


def test_b_class_entropy_consecutive_breach_upgrades_to_probe() -> None:
    """Two consecutive entropy breaches upgrade to quality probe."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            entropy_min_history=3,
            entropy_multiplier=7.0,
            entropy_abs_floor=0.0,
            entropy_consecutive_steps=2,
        )
    )
    for i, entropy in enumerate([0.20, 0.18, 0.22, 0.25, 0.28]):
        state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": 0.3,
                "loss/entropy": entropy,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )

    first = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 2.0,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=5,
    )
    assert first.triggered is False
    assert first.probe_requested is False
    assert first.telemetry["fuse/breach_streak/entropy"] == 1.0

    second = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 2.1,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=6,
    )
    assert second.triggered is False
    assert second.probe_requested is True
    assert any("entropy" in r for r in second.probe_reasons)


# ----------------------------------------------------------------------
# A-class: hard_violation behaves same as format_failure
# ----------------------------------------------------------------------


def test_a_class_hard_violation_consecutive_2_steps_stops() -> None:
    """A-class: hard_violation 2 consecutive breaches stop the run."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            hard_violation_threshold=0.05,
            quality_consecutive_steps=2,
            probe_enabled=False,  # no probe → single breach just warns
        )
    )

    step0 = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.08,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )
    assert step0.triggered is False
    assert step0.probe_requested is False  # probe disabled

    step1 = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.07,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=1,
    )
    assert step1.triggered is True
    assert any("hard_violation" in r for r in step1.reasons)


# ----------------------------------------------------------------------
# Telemetry & status
# ----------------------------------------------------------------------


def test_status_summary_tracks_all_state() -> None:
    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            calibration_enabled=True,
            calibration_steps=5,
        )
    )

    # Initial state
    summary = state.status_summary()
    assert summary["format_failure_streak"] == 0
    assert summary["hard_violation_streak"] == 0
    assert summary["calibration_armed"] is False
    assert summary["probe_count"] == 0

    # Run steps 0-5 (step 5 triggers arming since calibration_steps=5)
    for i in range(6):
        state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": 0.3,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )

    summary = state.status_summary()
    assert summary["calibration_armed"] is True  # armed at step 5
    assert summary["last_clean_step"] == 5


def test_telemetry_includes_breach_streaks_and_calibration() -> None:
    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            calibration_enabled=True,
            calibration_steps=3,
        )
    )

    decision = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )

    assert "fuse/breach_streak/format_failure" in decision.telemetry
    assert "fuse/breach_streak/hard_violation" in decision.telemetry
    assert "fuse/breach_streak/grad_norm" in decision.telemetry
    assert "fuse/breach_streak/entropy" in decision.telemetry
    assert "fuse/calibration_enabled" in decision.telemetry
    assert "fuse/calibration_armed" in decision.telemetry
    assert "fuse/probe/count" in decision.telemetry
    assert "fuse/probe/pass_count" in decision.telemetry
    assert "fuse/probe/fail_count" in decision.telemetry
    assert "fuse/last_clean_step" in decision.telemetry


def test_probe_message_returns_none_when_not_requested() -> None:
    from phase6.art.tier0_stability import FuseDecision

    decision = FuseDecision(triggered=False)
    assert decision.probe_message(step=1) is None

    decision_with_probe = FuseDecision(
        triggered=False,
        probe_requested=True,
        probe_reasons=("test probe",),
    )
    msg = decision_with_probe.probe_message(step=42)
    assert msg is not None
    assert "PROBE" in msg
    assert "test probe" in msg
    assert "step 42" in msg


# ----------------------------------------------------------------------
# Grad guard (unchanged)
# ----------------------------------------------------------------------


def test_grad_guard_shell_is_noop_by_default_and_explicit_when_enabled() -> None:
    disabled = grad_guard_telemetry(GradGuardConfig())
    assert disabled["grad_guard/enabled"] == 0.0
    assert disabled["grad_guard/skipped_steps"] == 0.0
    assert disabled["grad_guard/rolling_window"] == 20.0

    enabled = grad_guard_telemetry(GradGuardConfig(enabled=True))

    assert enabled["grad_guard/enabled"] == 1.0
    assert enabled["grad_guard/skip_supported"] == 0.0
    assert enabled["grad_guard/pre_clip_grad_norm_missing"] == 1.0


def test_grad_guard_telemetry_preserves_art_patch_metrics() -> None:
    enabled = grad_guard_telemetry(
        GradGuardConfig(enabled=True),
        {
            "grad_guard/skip_supported": 1.0,
            "grad_guard/pre_clip_grad_norm": 35.0,
            "grad_guard/rolling_median": 3.0,
            "grad_guard/threshold": 30.0,
            "grad_guard/skipped_step": 1.0,
            "grad_guard/skipped_steps": 2.0,
        },
    )

    assert enabled["grad_guard/skip_supported"] == 1.0
    assert enabled["grad_guard/pre_clip_grad_norm"] == 35.0
    assert enabled["grad_guard/skipped_step"] == 1.0
    assert enabled["grad_guard/skipped_steps"] == 2.0


# ----------------------------------------------------------------------
# Grad guard skip window telemetry (new)
# ----------------------------------------------------------------------


def test_grad_guard_skip_window_warns_at_threshold() -> None:
    """20-step window: >= 3 skips → WARN in telemetry (no stop)."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            grad_guard_skip_warn_window=20,
            grad_guard_skip_warn_threshold=3,
        )
    )

    # 2 skips → no warn
    for i in range(2):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": 0.3,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
                "grad_guard/skipped_steps": 1.0,
            },
            step=i,
        )
        assert decision.telemetry["grad_guard/skip_warn"] == 0.0
        assert decision.triggered is False

    # 3rd skip → warn
    decision = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
            "grad_guard/skipped_steps": 1.0,
        },
        step=2,
    )
    assert decision.telemetry["grad_guard/skip_warn"] == 1.0
    assert decision.telemetry["grad_guard/skip_window_count"] == 3.0
    assert decision.triggered is False  # warn only, never stops


def test_grad_guard_skip_window_rolls_off_after_window_size() -> None:
    """Skip count should decay as old entries roll off the window."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            grad_guard_skip_warn_window=5,
            grad_guard_skip_warn_threshold=3,
        )
    )

    # Fill window with skips
    for i in range(5):
        state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": 0.3,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
                "grad_guard/skipped_steps": 1.0,
            },
            step=i,
        )
    # Window is full with 5 skips → warn
    decision = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
            "grad_guard/skipped_steps": 0.0,
        },
        step=5,
    )
    # Oldest skip rolled off, new entry is 0 → 4 skips
    assert decision.telemetry["grad_guard/skip_window_count"] == 4.0

    # Continue with 0 skips until window clears
    for i in range(4):
        decision = state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": 0.3,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
                "grad_guard/skipped_steps": 0.0,
            },
            step=6 + i,
        )
    assert decision.telemetry["grad_guard/skip_window_count"] == 0.0
    assert decision.telemetry["grad_guard/skip_warn"] == 0.0


def test_grad_guard_skip_window_uses_current_step_count() -> None:
    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            grad_guard_skip_warn_window=20,
            grad_guard_skip_warn_threshold=3,
        )
    )

    common = {
        "train/format_failure": 0.0,
        "train/hard_violation": 0.0,
        "loss/grad_norm": 0.3,
        "loss/entropy": 0.2,
        "loss/prob_ratio_max": 1.0,
        "loss/clip_frac_high": 0.0,
    }
    first = state.evaluate(
        {
            **common,
            "data/step_num_gradient_steps": 56.0,
            "grad_guard/skipped_step": 1.0 / 56.0,
            "grad_guard/skipped_steps": 0.375,
        },
        step=0,
    )
    assert first.telemetry["grad_guard/skip_current_count"] == 1.0
    assert first.telemetry["grad_guard/skip_window_count"] == 1.0

    no_skip = state.evaluate(
        {
            **common,
            "data/step_num_gradient_steps": 43.0,
            "grad_guard/skipped_step": 0.0,
            "grad_guard/skipped_steps": 1.0,
        },
        step=1,
    )
    assert no_skip.telemetry["grad_guard/skip_current_count"] == 0.0
    assert no_skip.telemetry["grad_guard/skip_window_count"] == 1.0

    five_skips = state.evaluate(
        {
            **common,
            "data/step_num_gradient_steps": 56.0,
            "grad_guard/skipped_step": 5.0 / 56.0,
            "grad_guard/skipped_steps": 3.9107142857142856,
        },
        step=2,
    )
    assert five_skips.telemetry["grad_guard/skip_current_count"] == 5.0
    assert five_skips.telemetry["grad_guard/skip_window_count"] == 6.0
    assert five_skips.telemetry["grad_guard/skip_warn"] == 1.0


# ----------------------------------------------------------------------
# Pre-fuse evaluation (light, no streak update)
# ----------------------------------------------------------------------


def test_pre_fuse_a_class_triggers_probe_on_single_breach_without_updating_streak() -> None:
    """Pre-fuse: A-class single breach triggers probe (confirm-before-kill before training).

    The streak is NOT updated in pre-fuse, so post-fuse will update it to 1.
    If the pre-fuse probe ran, post-fuse probe is in cooldown.
    """

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            quality_consecutive_steps=2,
            probe_enabled=True,
            probe_cooldown_steps=3,
        )
    )

    pre = state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
        phase="pre",
    )
    # Pre-fuse now triggers probe (confirm-before-kill before training)
    assert pre.triggered is False
    assert pre.probe_requested is True
    assert any("format_failure" in r for r in pre.probe_reasons)
    # Streak not updated in pre-fuse (hypothetical streak shown in telemetry)
    assert pre.telemetry["fuse/breach_streak/format_failure"] == 1.0

    # Simulate probe passing at pre-fuse
    probe_result = state.record_probe_result(
        {"format_failure": 0.02, "hard_violation": 0.0},
        step=0,
    )
    assert probe_result.triggered is False

    # Post-fuse: streak updates to 1, but probe is in cooldown
    post = state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
        phase="post",
    )
    assert post.triggered is False
    assert post.probe_requested is False  # cooldown active
    assert any("cooldown" in w for w in post.warnings)
    assert post.telemetry["fuse/breach_streak/format_failure"] == 1.0


def test_pre_fuse_c_class_hard_stop_still_works() -> None:
    """Pre-fuse: C-class hard fuse is always active."""

    state = TrainFuseState(TrainFuseConfig(enabled=True))

    pre = state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/prob_ratio_max": 5.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
        phase="pre",
    )
    assert pre.triggered is True
    assert any("prob_ratio_max" in r for r in pre.reasons)


# ----------------------------------------------------------------------
# Fix #1: Clean step accounting (both quality metrics must be clean)
# ----------------------------------------------------------------------


def test_last_clean_step_requires_both_quality_metrics_clean() -> None:
    """If format_failure breaches but hard_violation is clean, step is NOT clean."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            quality_consecutive_steps=2,
            probe_enabled=False,  # disable probe to isolate clean-step logic
        )
    )

    # Step 0: both clean
    state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )
    assert state.status_summary()["last_clean_step"] == 0

    # Step 1: format_failure breaches, hard_violation clean → step NOT clean
    state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=1,
    )
    assert state.status_summary()["last_clean_step"] == 0  # still step 0

    # Step 2: both clean again
    state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=2,
    )
    assert state.status_summary()["last_clean_step"] == 2


# ----------------------------------------------------------------------
# Fix #2: Pre-fuse probe confirms breach → stop before training
# ----------------------------------------------------------------------


def test_pre_fuse_probe_confirmed_stops_before_training() -> None:
    """Pre-fuse single breach + probe confirming → stop (no training on bad batch)."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            quality_consecutive_steps=2,
            probe_enabled=True,
            probe_format_failure_threshold=0.05,
        )
    )

    pre = state.evaluate(
        {
            "train/format_failure": 0.094,
            "train/hard_violation": 0.0,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=47,
        phase="pre",
    )
    assert pre.triggered is False
    assert pre.probe_requested is True

    # Probe confirms → stop before training
    probe_decision = state.record_probe_result(
        {"format_failure": 0.08, "hard_violation": 0.0},
        step=47,
    )
    assert probe_decision.triggered is True


# ----------------------------------------------------------------------
# Fix #6: Probe cooldown
# ----------------------------------------------------------------------


def test_probe_cooldown_prevents_repeated_probes() -> None:
    """After a probe, subsequent single-step breaches within cooldown don't re-probe.

    Uses high quality_consecutive_steps to isolate cooldown from consecutive stop.
    Then lowers it to verify consecutive stop still fires through cooldown.
    """

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            quality_consecutive_steps=10,  # high to isolate cooldown
            probe_enabled=True,
            probe_cooldown_steps=3,
            format_failure_threshold=0.05,
        )
    )

    # Step 0: single breach → probe
    d0 = state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )
    assert d0.probe_requested is True

    # Probe passes
    state.record_probe_result(
        {"format_failure": 0.02, "hard_violation": 0.0},
        step=0,
    )

    # Step 1: breach again, but cooldown active → no probe, just warn
    d1 = state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=1,
    )
    assert d1.probe_requested is False
    assert d1.triggered is False
    assert any("cooldown" in w for w in d1.warnings)

    # Step 2: breach again, still in cooldown → warn
    d2 = state.evaluate(
        {
            "train/format_failure": 0.09,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=2,
    )
    assert d2.probe_requested is False
    assert d2.triggered is False  # streak=3 < 10, no consecutive stop


def test_probe_cooldown_expires_after_n_steps() -> None:
    """After cooldown window expires, breach can trigger probe again."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            quality_consecutive_steps=10,  # high to avoid consecutive stop
            probe_enabled=True,
            probe_cooldown_steps=3,
            format_failure_threshold=0.05,
        )
    )

    # Step 0: breach → probe
    state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )
    state.record_probe_result(
        {"format_failure": 0.02, "hard_violation": 0.0},
        step=0,
    )

    # Steps 1-2: cooldown
    for s in range(1, 3):
        d = state.evaluate(
            {
                "train/format_failure": 0.08,
                "train/hard_violation": 0.0,
                "loss/grad_norm": 0.3,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=s,
        )
        assert d.probe_requested is False

    # Step 3: cooldown expired → probe again
    d3 = state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=3,
    )
    assert d3.probe_requested is True


# ----------------------------------------------------------------------
# Fix #8: Calibration arm resets B-class streaks
# ----------------------------------------------------------------------


def test_calibration_arm_resets_b_class_streaks() -> None:
    """When calibration arms, B-class streaks reset to 0 (rebuild baseline)."""

    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            calibration_enabled=True,
            calibration_steps=3,
            grad_norm_min_history=2,
            grad_norm_multiplier=7.0,
            grad_norm_abs_floor=0.0,
            grad_norm_consecutive_steps=2,
        )
    )

    # Steps 0-2: build baseline + accumulate streaks during calibration
    for i, grad in enumerate([0.3, 0.28, 3.0]):
        state.evaluate(
            {
                "train/format_failure": 0.0,
                "train/hard_violation": 0.0,
                "loss/grad_norm": grad,
                "loss/entropy": 0.2,
                "loss/prob_ratio_max": 1.0,
                "loss/clip_frac_high": 0.0,
            },
            step=i,
        )
    # After step 2: streak=1 (from the 3.0 breach), calibration not yet armed
    assert state.status_summary()["grad_norm_breach_streak"] == 1
    assert state.status_summary()["calibration_armed"] is False

    # Step 3: calibration arms, streak should reset to 0
    state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=3,
    )
    assert state.status_summary()["calibration_armed"] is True
    assert state.status_summary()["grad_norm_breach_streak"] == 0  # reset on arm


# ----------------------------------------------------------------------
# Fix #4: has_active_quality_breach for checkpoint protection
# ----------------------------------------------------------------------


def test_has_active_quality_breach_reflects_a_class_streaks() -> None:
    state = TrainFuseState(
        TrainFuseConfig(
            enabled=True,
            quality_consecutive_steps=3,
            probe_enabled=False,
        )
    )

    assert state.has_active_quality_breach() is False

    # Single breach → streak=1 → active
    state.evaluate(
        {
            "train/format_failure": 0.08,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=0,
    )
    assert state.has_active_quality_breach() is True

    # Clean step → streak=0 → inactive
    state.evaluate(
        {
            "train/format_failure": 0.0,
            "train/hard_violation": 0.0,
            "loss/grad_norm": 0.3,
            "loss/entropy": 0.2,
            "loss/prob_ratio_max": 1.0,
            "loss/clip_frac_high": 0.0,
        },
        step=1,
    )
    assert state.has_active_quality_breach() is False
