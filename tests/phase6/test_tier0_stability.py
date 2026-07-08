from __future__ import annotations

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


def test_env_parsing_for_lr_fuse_and_grad_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LR_SCHEDULE", "linear_decay")
    monkeypatch.setenv("LR_END", "3e-6")
    monkeypatch.setenv("PHASE6_TRAIN_FUSE_ENABLED", "1")
    monkeypatch.setenv("PHASE6_FUSE_HARD_VIOLATION_THRESHOLD", "0.07")
    monkeypatch.setenv("PHASE6_GRAD_GUARD_ENABLED", "true")
    monkeypatch.setenv("PHASE6_GRAD_GUARD_MULTIPLIER", "12")

    assert minloop_launcher._env_lr_schedule() == "linear_decay"
    assert minloop_launcher._env_optional_float("LR_END") == pytest.approx(3e-6)
    assert minloop_launcher._train_fuse_config().enabled is True
    assert minloop_launcher._train_fuse_config().hard_violation_threshold == pytest.approx(0.07)
    assert minloop_launcher._grad_guard_config().enabled is True
    assert minloop_launcher._grad_guard_config().multiplier == pytest.approx(12.0)


def test_fuse_missing_metrics_are_recorded_without_triggering() -> None:
    state = TrainFuseState(TrainFuseConfig(enabled=True))

    decision = state.evaluate({"loss/grad_norm": 1.0})

    assert decision.triggered is False
    assert "format_failure" in decision.missing_metrics
    assert decision.telemetry["fuse/missing/format_failure"] == 1.0


def test_fuse_triggers_on_thresholds_and_entropy_rolling_median() -> None:
    state = TrainFuseState(TrainFuseConfig(enabled=True, entropy_min_history=1))

    first = state.evaluate(
        {
            "train/rollout/format_failure_rate": 0.0,
            "train/rollout/hard_violation_rate": 0.0,
            "loss/grad_norm": 1.0,
            "loss/prob_ratio_max": 1.2,
            "loss/clip_frac_high": 0.0,
            "loss/entropy": 1.0,
        }
    )
    second = state.evaluate(
        {
            "train/rollout/format_failure_rate": 0.06,
            "train/rollout/hard_violation_rate": 0.0,
            "loss/grad_norm": 2.1,
            "loss/prob_ratio_max": 4.1,
            "loss/clip_frac_high": 0.002,
            "loss/entropy": 2.1,
        }
    )

    assert first.triggered is False
    assert second.triggered is True
    assert any("format_failure" in reason for reason in second.reasons)
    assert any("grad_norm" in reason for reason in second.reasons)
    assert any("prob_ratio_max" in reason for reason in second.reasons)
    assert any("clip_frac_high" in reason for reason in second.reasons)
    assert any("entropy" in reason for reason in second.reasons)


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
