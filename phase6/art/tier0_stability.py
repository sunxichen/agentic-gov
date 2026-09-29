"""Tier 0 stability plumbing for Phase 6 strict GRPO runs.

This module deliberately stays framework-agnostic.  ART internals still own the
optimizer; Phase 6 only computes per-step LR values and evaluates run-level
fuses over metrics that already exist.

Tiered fuse design (ADR D7, 2026-07-10):

* **A-class** (quality signals: format_failure / hard_violation) — *the only
  class with stop authority*.  Two paths to stop:
  (a) consecutive ``quality_consecutive_steps`` breaches (> threshold), or
  (b) single-step breach → on-demand mini-val probe → probe confirms → stop.
  When stopped, the last clean checkpoint is recorded as best candidate.

* **B-class** (optimisation stats: grad_norm / entropy) — *never stops
  directly*.  Breach = value > ``max(abs_floor, k × rolling_median)``.  After
  ``consecutive_steps`` breaches (and when calibration is armed), B-class
  *upgrades*: warns + triggers an A-class probe.  The quality probe result
  decides stop/continue.

* **C-class** (drift / numerical: prob_ratio_max / clip_frac_high) — hard fuse,
  thresholds unchanged.

* **D-class** (calibration protocol) — first ``calibration_steps`` steps:
  B-class only warns (no upgrade).  After calibration window, B-class auto-arms.
  A/C-class are always online.  Enabled via ``calibration_enabled`` for the
  first run after pool/reward/sampler changes.

Design principle: *rather miss than false-positive* (宁可漏杀，不可错杀).
"""

from __future__ import annotations

import json
import math
import os
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from statistics import median
from typing import Any

LR_SCHEDULE_CONSTANT = "constant"
LR_SCHEDULE_LINEAR_DECAY = "linear_decay"
LR_SCHEDULE_COSINE_DECAY = "cosine_decay"
SUPPORTED_LR_SCHEDULES = frozenset(
    {LR_SCHEDULE_CONSTANT, LR_SCHEDULE_LINEAR_DECAY, LR_SCHEDULE_COSINE_DECAY}
)

_ALIASES_FORMAT_FAILURE: tuple[str, ...] = (
    "train/format_failure",
    "format_failure",
    "train/rollout/format_failure_rate",
    "rollout/format_failure_rate",
)
_ALIASES_HARD_VIOLATION: tuple[str, ...] = (
    "train/hard_violation",
    "hard_violation",
    "train/rollout/hard_violation_rate",
    "rollout/hard_violation_rate",
)
_ALIASES_GRAD_NORM: tuple[str, ...] = ("loss/grad_norm", "grad_norm")
_ALIASES_ENTROPY: tuple[str, ...] = ("entropy", "loss/entropy")
_ALIASES_PROB_RATIO_MAX: tuple[str, ...] = ("loss/prob_ratio_max", "prob_ratio_max")
_ALIASES_CLIP_FRAC_HIGH: tuple[str, ...] = ("loss/clip_frac_high", "clip_frac_high")

_ALIASES_PROBE_FORMAT_FAILURE: tuple[str, ...] = (
    "probe/format_failure",
    "format_failure",
    "rollout/format_failure_rate",
)
_ALIASES_PROBE_HARD_VIOLATION: tuple[str, ...] = (
    "probe/hard_violation",
    "hard_violation",
    "rollout/hard_violation_rate",
)


@dataclass(frozen=True, slots=True)
class LRScheduleConfig:
    """Learning-rate schedule owned by the Phase 6 loop."""

    schedule: str = LR_SCHEDULE_CONSTANT
    base_lr: float = 1e-5
    start_lr: float | None = None
    end_lr: float | None = None


@dataclass(frozen=True, slots=True)
class GradGuardConfig:
    """Abnormal grad guard config shared with the CUDA-side ART patch.

    The Phase 6 wrapper carries the knobs and telemetry; the actual pre-clip
    optimizer-step skip is implemented by ``patches/art/phase6-tier0-grad-guard.patch``.
    Defaults remain disabled so legacy runs are unchanged.
    """

    enabled: bool = False
    rolling_window: int = 20
    multiplier: float = 10.0
    abs_floor: float = 2.0


@dataclass(frozen=True, slots=True)
class TrainFuseConfig:
    """Run-level tiered stop-loss config (ADR D7).

    The fuse is opt-in.  Missing metrics are recorded but never fail a run.

    Tier structure:
    - **A-class** (quality): only class with stop authority.
    - **B-class** (optimisation stats): warn + trigger A-class probe, never stop.
    - **C-class** (drift/numerical): hard fuse, thresholds unchanged.
    - **D-class** (calibration): B-class warn-only for first N steps, then auto-arm.

    Deprecated fields (kept for backward-compat env parsing, no longer used):
    - ``grad_norm_threshold``: replaced by ``grad_norm_multiplier`` / ``grad_norm_abs_floor``.
    - ``quality_hard_min_step``: A-class is always online; field defaults to 0.
    """

    enabled: bool = False

    # --- A-class: quality signals (only class with stop authority) ---
    format_failure_threshold: float = 0.05
    hard_violation_threshold: float = 0.05
    quality_consecutive_steps: int = 2

    # --- A-class probe (confirm-before-kill) ---
    probe_enabled: bool = True
    probe_task_count: int = 50
    probe_cooldown_steps: int = 3
    probe_format_failure_threshold: float = 0.05
    probe_hard_violation_threshold: float = 0.05

    # --- B-class: optimisation stats (never stop directly) ---
    grad_norm_multiplier: float = 7.0
    grad_norm_rolling_window: int = 20
    grad_norm_abs_floor: float = 2.0
    grad_norm_consecutive_steps: int = 2
    grad_norm_min_history: int = 5

    entropy_multiplier: float = 2.5
    entropy_rolling_window: int = 20
    entropy_abs_floor: float = 0.8
    entropy_consecutive_steps: int = 2
    entropy_min_history: int = 5

    # --- C-class: drift / numerical (hard fuse, unchanged) ---
    prob_ratio_max_threshold: float = 4.0
    clip_frac_high_threshold: float = 1e-3
    clip_frac_high_hard_stop: bool = False

    # --- D-class: calibration protocol ---
    calibration_steps: int = 10
    calibration_enabled: bool = False

    # --- Grad guard skip telemetry ---
    grad_guard_skip_warn_window: int = 20
    grad_guard_skip_warn_threshold: int = 3

    # --- Deprecated (kept for backward-compat, no longer used) ---
    # Formerly: absolute grad_norm threshold for direct stop.
    grad_norm_threshold: float = 2.0
    # Formerly: A-class only hard-stop after this step. Now A-class is always online.
    quality_hard_min_step: int = 0


@dataclass(frozen=True, slots=True)
class FuseDecision:
    """Outcome of a fuse evaluation.

    ``triggered`` means the run should stop immediately.
    ``probe_requested`` means a mini-val probe should be run; the run should
    *not* stop yet — the probe result decides.
    These two flags are mutually exclusive: if ``probe_requested`` is True,
    ``triggered`` is False.
    """

    triggered: bool
    reasons: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    missing_metrics: tuple[str, ...] = ()
    probe_requested: bool = False
    probe_reasons: tuple[str, ...] = ()
    telemetry: dict[str, float | str] = field(default_factory=dict)

    def message(self, *, step: int) -> str:
        if not self.triggered:
            return f"Phase 6 train fuse not triggered at step {step}"
        return f"Phase 6 train fuse triggered at step {step}: " + "; ".join(self.reasons)

    def warning_message(self, *, step: int) -> str | None:
        if not self.warnings:
            return None
        return f"Phase 6 train fuse WARN at step {step}: " + "; ".join(self.warnings)

    def probe_message(self, *, step: int) -> str | None:
        if not self.probe_requested:
            return None
        return f"Phase 6 train fuse PROBE requested at step {step}: " + "; ".join(
            self.probe_reasons
        )


class TrainFuseState:
    """Stateful tiered fuse evaluator (ADR D7).

    Call ``evaluate(metrics, step=step, phase="post")`` after training for the
    full A/B/C-class check.  Call ``evaluate(metrics, step=step, phase="pre")``
    before training for a light check (A-class warn-only + C-class hard stop).

    When ``probe_requested`` is True in the returned decision, the caller should
    run a mini-val probe and feed the result back via ``record_probe_result``.
    """

    def __init__(self, config: TrainFuseConfig) -> None:
        self.config = config

        # A-class state
        self._format_failure_streak: int = 0
        self._hard_violation_streak: int = 0
        self._last_clean_step: int | None = None

        # B-class state
        gw = max(1, config.grad_norm_rolling_window)
        ew = max(1, config.entropy_rolling_window)
        self._grad_norm_history: deque[float] = deque(maxlen=gw)
        self._grad_norm_breach_streak: int = 0
        self._entropy_history: deque[float] = deque(maxlen=ew)
        self._entropy_breach_streak: int = 0

        # D-class state
        self._calibration_armed: bool = not config.calibration_enabled

        # Probe state
        self._probe_count: int = 0
        self._probe_pass_count: int = 0
        self._probe_fail_count: int = 0
        self._last_probe_step: int | None = None

        # Grad guard skip window
        sw = max(1, config.grad_guard_skip_warn_window)
        self._skip_history: deque[int] = deque(maxlen=sw)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(
        self,
        metrics: dict[str, Any],
        *,
        step: int | None = None,
        phase: str = "post",
    ) -> FuseDecision:
        """Full (``phase="post"``) or light (``phase="pre"``) fuse evaluation.

        Post-fuse: A-class streak update + probe trigger, B-class full check,
        C-class hard fuse.
        Pre-fuse: A-class streak read (not updated) + probe trigger for single
        breaches (confirm-before-kill *before* training), C-class hard fuse,
        B-class skipped (no training metrics yet).
        """
        if not self.config.enabled:
            return FuseDecision(triggered=False, telemetry={"fuse/enabled": 0.0})

        is_post = phase == "post"
        reasons: list[str] = []
        warnings: list[str] = []
        missing: list[str] = []
        probe_reasons: list[str] = []
        telemetry: dict[str, float | str] = {"fuse/enabled": 1.0}
        if step is not None:
            telemetry["fuse/step"] = float(step)

        # D-class: calibration arming (post-fuse only, needs step)
        if is_post:
            self._maybe_arm_calibration(step, telemetry)
        else:
            telemetry["fuse/calibration_enabled"] = 1.0 if self.config.calibration_enabled else 0.0
            telemetry["fuse/calibration_armed"] = 1.0 if self._calibration_armed else 0.0

        # A-class: quality signals
        self._check_a_class(
            metrics,
            is_post=is_post,
            step=step,
            reasons=reasons,
            warnings=warnings,
            missing=missing,
            telemetry=telemetry,
            probe_reasons=probe_reasons,
        )

        # B-class: optimisation stats (post-fuse only)
        if is_post:
            self._check_b_class(
                metrics,
                step=step,
                warnings=warnings,
                missing=missing,
                telemetry=telemetry,
                probe_reasons=probe_reasons,
            )

        # C-class: drift / numerical (hard fuse)
        self._check_c_class(
            metrics,
            reasons=reasons,
            warnings=warnings,
            missing=missing,
            telemetry=telemetry,
        )

        # Grad guard skip window telemetry (post-fuse only)
        if is_post:
            self._update_skip_window(metrics, telemetry)

        # Summary telemetry
        telemetry["fuse/triggered"] = 1.0 if reasons else 0.0
        telemetry["fuse/probe_requested"] = 1.0 if probe_reasons else 0.0
        telemetry["fuse/warning_count"] = float(len(warnings))
        telemetry["fuse/missing_metric_count"] = float(len(missing))
        telemetry["fuse/probe/count"] = float(self._probe_count)
        telemetry["fuse/probe/pass_count"] = float(self._probe_pass_count)
        telemetry["fuse/probe/fail_count"] = float(self._probe_fail_count)
        telemetry["fuse/last_clean_step"] = (
            float(self._last_clean_step) if self._last_clean_step is not None else -1.0
        )
        if warnings:
            telemetry["fuse/warnings"] = ";".join(warnings)
        if missing:
            telemetry["fuse/missing_metrics"] = ",".join(missing)

        return FuseDecision(
            triggered=bool(reasons),
            reasons=tuple(reasons),
            warnings=tuple(warnings),
            missing_metrics=tuple(missing),
            probe_requested=bool(probe_reasons),
            probe_reasons=tuple(probe_reasons),
            telemetry=telemetry,
        )

    def record_probe_result(
        self,
        probe_metrics: dict[str, Any],
        *,
        step: int | None = None,
    ) -> FuseDecision:
        """Evaluate mini-val probe results to decide stop/continue.

        Returns a ``FuseDecision`` with ``triggered=True`` if the probe
        confirms a quality breach (format_failure or hard_violation above
        probe thresholds).
        """
        self._probe_count += 1
        self._last_probe_step = step

        fmt_found = _first_numeric(probe_metrics, _ALIASES_PROBE_FORMAT_FAILURE)
        hv_found = _first_numeric(probe_metrics, _ALIASES_PROBE_HARD_VIOLATION)

        fmt_value = fmt_found[1] if fmt_found is not None else None
        hv_value = hv_found[1] if hv_found is not None else None

        fmt_threshold = self.config.probe_format_failure_threshold
        hv_threshold = self.config.probe_hard_violation_threshold

        reasons: list[str] = []
        telemetry: dict[str, float | str] = {
            "fuse/probe/count": float(self._probe_count),
            "fuse/probe/format_failure_threshold": float(fmt_threshold),
            "fuse/probe/hard_violation_threshold": float(hv_threshold),
        }
        if fmt_value is not None:
            telemetry["fuse/probe/format_failure"] = float(fmt_value)
        if hv_value is not None:
            telemetry["fuse/probe/hard_violation"] = float(hv_value)
        if step is not None:
            telemetry["fuse/probe/step"] = float(step)

        triggered = False
        if fmt_value is not None and fmt_value > fmt_threshold:
            triggered = True
            reasons.append(f"probe format_failure={fmt_value:g} > {fmt_threshold:g}")
        if hv_value is not None and hv_value > hv_threshold:
            triggered = True
            reasons.append(f"probe hard_violation={hv_value:g} > {hv_threshold:g}")

        if triggered:
            self._probe_fail_count += 1
            telemetry["fuse/probe/result"] = 1.0  # 1 = fail → stop
        else:
            self._probe_pass_count += 1
            telemetry["fuse/probe/result"] = 0.0  # 0 = pass → continue

        telemetry["fuse/probe/pass_count"] = float(self._probe_pass_count)
        telemetry["fuse/probe/fail_count"] = float(self._probe_fail_count)

        return FuseDecision(
            triggered=triggered,
            reasons=tuple(reasons),
            telemetry=telemetry,
        )

    def status_summary(self) -> dict[str, Any]:
        """Return a serialisable snapshot of internal state for JSON logging."""
        return {
            "format_failure_streak": self._format_failure_streak,
            "hard_violation_streak": self._hard_violation_streak,
            "grad_norm_breach_streak": self._grad_norm_breach_streak,
            "entropy_breach_streak": self._entropy_breach_streak,
            "calibration_armed": self._calibration_armed,
            "probe_count": self._probe_count,
            "probe_pass_count": self._probe_pass_count,
            "probe_fail_count": self._probe_fail_count,
            "last_clean_step": self._last_clean_step,
            "last_probe_step": self._last_probe_step,
        }

    def has_active_quality_breach(self) -> bool:
        """Return True if any A-class streak is non-zero (for checkpoint protection)."""
        return self._format_failure_streak > 0 or self._hard_violation_streak > 0

    def _probe_in_cooldown(self, step: int | None) -> bool:
        """Check if a recent probe was run within the cooldown window."""
        if self._last_probe_step is None or step is None:
            return False
        return (step - self._last_probe_step) < self.config.probe_cooldown_steps

    # ------------------------------------------------------------------
    # Internal: D-class calibration
    # ------------------------------------------------------------------

    def _maybe_arm_calibration(self, step: int | None, telemetry: dict[str, float | str]) -> None:
        telemetry["fuse/calibration_enabled"] = 1.0 if self.config.calibration_enabled else 0.0
        telemetry["fuse/calibration_steps"] = float(self.config.calibration_steps)
        if (
            self.config.calibration_enabled
            and not self._calibration_armed
            and step is not None
            and step >= self.config.calibration_steps
        ):
            self._calibration_armed = True
            # Reset B-class streaks: calibration window was for rebuilding
            # the rolling baseline; old streaks should not carry over.
            self._grad_norm_breach_streak = 0
            self._entropy_breach_streak = 0
            telemetry["fuse/calibration_armed_this_step"] = 1.0
        telemetry["fuse/calibration_armed"] = 1.0 if self._calibration_armed else 0.0

    # ------------------------------------------------------------------
    # Internal: A-class (quality signals)
    # ------------------------------------------------------------------

    def _check_a_class(
        self,
        metrics: dict[str, Any],
        *,
        is_post: bool,
        step: int | None,
        reasons: list[str],
        warnings: list[str],
        missing: list[str],
        telemetry: dict[str, float | str],
        probe_reasons: list[str],
    ) -> None:
        both_clean = True
        for canonical, aliases, threshold, streak_attr in (
            (
                "format_failure",
                _ALIASES_FORMAT_FAILURE,
                self.config.format_failure_threshold,
                "_format_failure_streak",
            ),
            (
                "hard_violation",
                _ALIASES_HARD_VIOLATION,
                self.config.hard_violation_threshold,
                "_hard_violation_streak",
            ),
        ):
            found = _first_numeric(metrics, aliases)
            if found is None:
                missing.append(canonical)
                telemetry[f"fuse/missing/{canonical}"] = 1.0
                continue

            key, value = found
            telemetry[f"fuse/value/{canonical}"] = value
            telemetry[f"fuse/threshold/{canonical}"] = threshold

            if value > threshold:
                both_clean = False
                if is_post:
                    streak = getattr(self, streak_attr) + 1
                    setattr(self, streak_attr, streak)
                else:
                    # Pre-fuse: read hypothetical next streak without updating
                    streak = getattr(self, streak_attr) + 1

                telemetry[f"fuse/breach_streak/{canonical}"] = float(streak)
                required = max(1, self.config.quality_consecutive_steps)
                detail = f"{key}={value:g} > {threshold:g}"

                if streak >= required:
                    reasons.append(f"{detail} (A-class: consecutive {streak}/{required})")
                elif self.config.probe_enabled and not self._probe_in_cooldown(step):
                    probe_reasons.append(f"{detail} (A-class: single-step breach, probe requested)")
                elif self.config.probe_enabled and self._probe_in_cooldown(step):
                    warnings.append(f"{detail} (A-class: single-step breach, probe in cooldown)")
                else:
                    warnings.append(f"{detail} (A-class: single-step breach, probe disabled)")
            else:
                if is_post:
                    setattr(self, streak_attr, 0)
                telemetry[f"fuse/breach_streak/{canonical}"] = float(getattr(self, streak_attr))

        # Only mark clean step when *both* quality metrics are clean
        if is_post and both_clean:
            self._last_clean_step = step

    # ------------------------------------------------------------------
    # Internal: B-class (optimisation stats)
    # ------------------------------------------------------------------

    def _check_b_class(
        self,
        metrics: dict[str, Any],
        *,
        step: int | None,
        warnings: list[str],
        missing: list[str],
        telemetry: dict[str, float | str],
        probe_reasons: list[str],
    ) -> None:
        self._check_b_class_metric(
            metrics,
            canonical="grad_norm",
            aliases=_ALIASES_GRAD_NORM,
            history=self._grad_norm_history,
            streak_attr="_grad_norm_breach_streak",
            multiplier=self.config.grad_norm_multiplier,
            abs_floor=self.config.grad_norm_abs_floor,
            min_history=self.config.grad_norm_min_history,
            consecutive_steps=self.config.grad_norm_consecutive_steps,
            step=step,
            warnings=warnings,
            missing=missing,
            telemetry=telemetry,
            probe_reasons=probe_reasons,
        )
        self._check_b_class_metric(
            metrics,
            canonical="entropy",
            aliases=_ALIASES_ENTROPY,
            history=self._entropy_history,
            streak_attr="_entropy_breach_streak",
            multiplier=self.config.entropy_multiplier,
            abs_floor=self.config.entropy_abs_floor,
            min_history=self.config.entropy_min_history,
            consecutive_steps=self.config.entropy_consecutive_steps,
            step=step,
            warnings=warnings,
            missing=missing,
            telemetry=telemetry,
            probe_reasons=probe_reasons,
        )

    def _check_b_class_metric(
        self,
        metrics: dict[str, Any],
        *,
        canonical: str,
        aliases: tuple[str, ...],
        history: deque[float],
        streak_attr: str,
        multiplier: float,
        abs_floor: float,
        min_history: int,
        consecutive_steps: int,
        step: int | None,
        warnings: list[str],
        missing: list[str],
        telemetry: dict[str, float | str],
        probe_reasons: list[str],
    ) -> None:
        found = _first_numeric(metrics, aliases)
        if found is None:
            missing.append(canonical)
            telemetry[f"fuse/missing/{canonical}"] = 1.0
            return

        _key, value = found
        telemetry[f"fuse/value/{canonical}"] = value
        history_len = len(history)
        telemetry[f"fuse/history_len/{canonical}"] = float(history_len)

        breach = False
        if history_len >= min_history:
            rolling = float(median(history))
            relative = multiplier * rolling
            threshold = max(float(abs_floor), relative)
            telemetry[f"fuse/rolling_median/{canonical}"] = rolling
            telemetry[f"fuse/threshold/{canonical}"] = threshold

            if value > threshold:
                breach = True
                streak = getattr(self, streak_attr) + 1
                setattr(self, streak_attr, streak)
            else:
                setattr(self, streak_attr, 0)
        else:
            telemetry[f"fuse/threshold/{canonical}"] = -1.0

        current_streak = getattr(self, streak_attr)
        telemetry[f"fuse/breach_streak/{canonical}"] = float(current_streak)

        if breach:
            required = max(1, consecutive_steps)
            if self._calibration_armed and current_streak >= required:
                if not self._probe_in_cooldown(step):
                    warnings.append(
                        f"B-class {canonical} breach (streak={current_streak}/{required}, "
                        f"upgraded → quality probe)"
                    )
                    probe_reasons.append(f"B-class {canonical} breach upgraded to quality probe")
                else:
                    warnings.append(
                        f"B-class {canonical} breach (streak={current_streak}/{required}, "
                        f"upgraded but probe in cooldown)"
                    )
            elif not self._calibration_armed:
                warnings.append(f"B-class {canonical} breach (calibration mode, warn-only)")
            else:
                warnings.append(
                    f"B-class {canonical} breach (streak={current_streak}/{required}, warn-only)"
                )

        history.append(value)

    # ------------------------------------------------------------------
    # Internal: C-class (drift / numerical, hard fuse)
    # ------------------------------------------------------------------

    def _check_c_class(
        self,
        metrics: dict[str, Any],
        *,
        reasons: list[str],
        warnings: list[str],
        missing: list[str],
        telemetry: dict[str, float | str],
    ) -> None:
        # prob_ratio_max — always hard stop
        found = _first_numeric(metrics, _ALIASES_PROB_RATIO_MAX)
        if found is None:
            missing.append("prob_ratio_max")
            telemetry["fuse/missing/prob_ratio_max"] = 1.0
        else:
            key, value = found
            threshold = self.config.prob_ratio_max_threshold
            telemetry["fuse/value/prob_ratio_max"] = value
            telemetry["fuse/threshold/prob_ratio_max"] = threshold
            if value > threshold:
                reasons.append(f"{key}={value:g} > {threshold:g} (C-class hard fuse)")

        # clip_frac_high — hard stop or warn depending on config
        found = _first_numeric(metrics, _ALIASES_CLIP_FRAC_HIGH)
        if found is None:
            missing.append("clip_frac_high")
            telemetry["fuse/missing/clip_frac_high"] = 1.0
        else:
            key, value = found
            threshold = self.config.clip_frac_high_threshold
            telemetry["fuse/value/clip_frac_high"] = value
            telemetry["fuse/threshold/clip_frac_high"] = threshold
            telemetry["fuse/clip_frac_high_hard_stop"] = (
                1.0 if self.config.clip_frac_high_hard_stop else 0.0
            )
            if value > threshold:
                detail = f"{key}={value:g} > {threshold:g}"
                if self.config.clip_frac_high_hard_stop:
                    reasons.append(f"{detail} (C-class hard fuse)")
                else:
                    warnings.append(
                        f"{detail} (C-class warn-only; "
                        f"set PHASE6_FUSE_CLIP_FRAC_HIGH_HARD_STOP=1 to hard-stop)"
                    )
                    telemetry["fuse/warn/clip_frac_high"] = 1.0

    # ------------------------------------------------------------------
    # Internal: grad guard skip window
    # ------------------------------------------------------------------

    def _update_skip_window(
        self, metrics: dict[str, Any], telemetry: dict[str, float | str]
    ) -> None:
        skipped_this_step = metrics.get("grad_guard/skipped_step")
        gradient_steps = metrics.get("data/step_num_gradient_steps")
        if isinstance(skipped_this_step, (bool, int, float)):
            if isinstance(gradient_steps, (bool, int, float)):
                skipped_count = round(
                    max(0.0, float(skipped_this_step)) * max(0.0, float(gradient_steps))
                )
            else:
                skipped_count = int(float(skipped_this_step) > 0.0)
            self._skip_history.append(skipped_count)
            telemetry["grad_guard/skip_current_count"] = float(skipped_count)
        else:
            skipped = metrics.get("grad_guard/skipped_steps")
            if isinstance(skipped, (bool, int, float)):
                skipped_count = max(0, int(skipped))
                self._skip_history.append(skipped_count)
                telemetry["grad_guard/skip_current_count"] = float(skipped_count)

        window_count = sum(self._skip_history)
        telemetry["grad_guard/skip_window_count"] = float(window_count)
        telemetry["grad_guard/skip_window_size"] = float(len(self._skip_history))
        telemetry["grad_guard/skip_warn_threshold"] = float(
            self.config.grad_guard_skip_warn_threshold
        )
        if window_count >= self.config.grad_guard_skip_warn_threshold:
            telemetry["grad_guard/skip_warn"] = 1.0
        else:
            telemetry["grad_guard/skip_warn"] = 0.0


# ----------------------------------------------------------------------
# LR schedule (unchanged)
# ----------------------------------------------------------------------


def compute_learning_rate(config: LRScheduleConfig, *, step: int, train_steps: int) -> float:
    """Return the LR for a zero-indexed training step."""

    schedule = normalize_lr_schedule(config.schedule)
    if schedule == LR_SCHEDULE_CONSTANT:
        return float(config.base_lr)

    start = float(config.start_lr if config.start_lr is not None else config.base_lr)
    end = float(config.end_lr if config.end_lr is not None else config.base_lr)
    if train_steps <= 1:
        return end
    clamped_step = min(max(step, 0), train_steps - 1)
    progress = clamped_step / (train_steps - 1)
    if schedule == LR_SCHEDULE_LINEAR_DECAY:
        return start + (end - start) * progress

    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return end + (start - end) * cosine


def normalize_lr_schedule(value: str) -> str:
    schedule = value.strip().lower()
    if schedule not in SUPPORTED_LR_SCHEDULES:
        supported = ", ".join(sorted(SUPPORTED_LR_SCHEDULES))
        raise ValueError(f"LR_SCHEDULE must be one of: {supported}")
    return schedule


# ----------------------------------------------------------------------
# Grad guard telemetry (unchanged)
# ----------------------------------------------------------------------


def grad_guard_telemetry(
    config: GradGuardConfig,
    metrics: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Emit wrapper telemetry without clobbering ART-side grad guard metrics."""

    source = metrics or {}
    telemetry = {
        "grad_guard/enabled": 1.0 if config.enabled else 0.0,
        "grad_guard/rolling_window": float(config.rolling_window),
        "grad_guard/multiplier": float(config.multiplier),
        "grad_guard/abs_floor": float(config.abs_floor),
    }
    patch_metric_keys = (
        "grad_guard/skip_supported",
        "grad_guard/pre_clip_grad_norm",
        "grad_guard/rolling_median",
        "grad_guard/threshold",
        "grad_guard/skipped_step",
        "grad_guard/skipped_steps",
        "grad_guard/history_len",
        "grad_guard/pre_clip_grad_norm_missing",
    )
    found_patch_metric = False
    for key in patch_metric_keys:
        value = source.get(key)
        if isinstance(value, (bool, int, float)):
            telemetry[key] = float(value)
            found_patch_metric = True
    if "grad_guard/skipped_steps" not in telemetry:
        telemetry["grad_guard/skipped_steps"] = 0.0
    if config.enabled and not found_patch_metric:
        telemetry.update(
            {
                "grad_guard/skip_supported": 0.0,
                "grad_guard/pre_clip_grad_norm_missing": 1.0,
            }
        )
    return telemetry


# ----------------------------------------------------------------------
# Fuse trigger persistence
# ----------------------------------------------------------------------


def record_fuse_trigger(
    decision: FuseDecision,
    *,
    step: int,
    state_summary: dict[str, Any] | None = None,
) -> None:
    """Persist a fuse status file when ``RUN_DIR`` is available."""

    run_dir = os.getenv("RUN_DIR")
    if not run_dir:
        return
    payload: dict[str, Any] = {
        "status": "tier0_fuse_triggered",
        "step": step,
        "triggered": decision.triggered,
        "reasons": list(decision.reasons),
        "probe_requested": decision.probe_requested,
        "probe_reasons": list(decision.probe_reasons),
        "warnings": list(decision.warnings),
        "missing_metrics": list(decision.missing_metrics),
        "telemetry": decision.telemetry,
    }
    if state_summary is not None:
        payload["state"] = state_summary
    path = Path(run_dir) / "tier0_fuse_status.json"
    try:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        return


def record_probe_result(
    decision: FuseDecision,
    *,
    step: int,
    state_summary: dict[str, Any] | None = None,
) -> None:
    """Persist probe result to ``tier0_fuse_probe.json`` when ``RUN_DIR`` is set."""

    run_dir = os.getenv("RUN_DIR")
    if not run_dir:
        return
    payload: dict[str, Any] = {
        "status": "tier0_fuse_probe",
        "step": step,
        "triggered": decision.triggered,
        "reasons": list(decision.reasons),
        "telemetry": decision.telemetry,
    }
    if state_summary is not None:
        payload["state"] = state_summary
    path = Path(run_dir) / "tier0_fuse_probe.json"
    try:
        path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    except OSError:
        return


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _first_numeric(metrics: dict[str, Any], aliases: tuple[str, ...]) -> tuple[str, float] | None:
    for key in aliases:
        value = metrics.get(key)
        if isinstance(value, bool):
            return key, float(value)
        if isinstance(value, (int, float)):
            return key, float(value)
    return None


__all__ = [
    "LR_SCHEDULE_CONSTANT",
    "LR_SCHEDULE_COSINE_DECAY",
    "LR_SCHEDULE_LINEAR_DECAY",
    "FuseDecision",
    "GradGuardConfig",
    "LRScheduleConfig",
    "TrainFuseConfig",
    "TrainFuseState",
    "compute_learning_rate",
    "grad_guard_telemetry",
    "normalize_lr_schedule",
    "record_fuse_trigger",
    "record_probe_result",
]
