"""Tier 0 stability plumbing for Phase 6 strict GRPO runs.

This module deliberately stays framework-agnostic.  ART internals still own the
optimizer; Phase 6 only computes per-step LR values and evaluates run-level
fuses over metrics that already exist.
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


@dataclass(frozen=True, slots=True)
class LRScheduleConfig:
    """Learning-rate schedule owned by the Phase 6 loop.

    ``base_lr`` preserves the historical ``LR`` behaviour.  For linear/cosine
    decay, ``start_lr`` defaults to ``base_lr`` and ``end_lr`` defaults to
    ``base_lr`` so opting into a schedule without an end value is still
    behaviourally conservative.
    """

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
    """Run-level stop-loss config.

    The fuse is opt-in.  Missing metrics are recorded but never fail a run; this
    lets the same config work across ART versions with different metric names.
    """

    enabled: bool = False
    format_failure_threshold: float = 0.05
    hard_violation_threshold: float = 0.05
    grad_norm_threshold: float = 2.0
    entropy_multiplier: float = 2.0
    entropy_rolling_window: int = 20
    entropy_min_history: int = 1
    prob_ratio_max_threshold: float = 4.0
    clip_frac_high_threshold: float = 1e-3


@dataclass(frozen=True, slots=True)
class FuseDecision:
    triggered: bool
    reasons: tuple[str, ...] = ()
    missing_metrics: tuple[str, ...] = ()
    telemetry: dict[str, float | str] = field(default_factory=dict)

    def message(self, *, step: int) -> str:
        if not self.triggered:
            return f"Phase 6 train fuse not triggered at step {step}"
        return f"Phase 6 train fuse triggered at step {step}: " + "; ".join(self.reasons)


class TrainFuseState:
    """Stateful fuse evaluator with rolling entropy median."""

    def __init__(self, config: TrainFuseConfig) -> None:
        self.config = config
        window = max(1, config.entropy_rolling_window)
        self._entropy_history: deque[float] = deque(maxlen=window)

    def evaluate(self, metrics: dict[str, Any]) -> FuseDecision:
        if not self.config.enabled:
            return FuseDecision(
                triggered=False,
                telemetry={"fuse/enabled": 0.0},
            )

        reasons: list[str] = []
        missing: list[str] = []
        telemetry: dict[str, float | str] = {"fuse/enabled": 1.0}

        self._check_threshold(
            metrics,
            canonical="format_failure",
            aliases=(
                "train/format_failure",
                "format_failure",
                "train/rollout/format_failure_rate",
                "rollout/format_failure_rate",
            ),
            threshold=self.config.format_failure_threshold,
            reasons=reasons,
            missing=missing,
            telemetry=telemetry,
        )
        self._check_threshold(
            metrics,
            canonical="hard_violation",
            aliases=(
                "train/hard_violation",
                "hard_violation",
                "train/rollout/hard_violation_rate",
                "rollout/hard_violation_rate",
            ),
            threshold=self.config.hard_violation_threshold,
            reasons=reasons,
            missing=missing,
            telemetry=telemetry,
        )
        self._check_threshold(
            metrics,
            canonical="loss_grad_norm",
            aliases=("loss/grad_norm", "grad_norm"),
            threshold=self.config.grad_norm_threshold,
            reasons=reasons,
            missing=missing,
            telemetry=telemetry,
        )
        self._check_threshold(
            metrics,
            canonical="loss_prob_ratio_max",
            aliases=("loss/prob_ratio_max", "prob_ratio_max"),
            threshold=self.config.prob_ratio_max_threshold,
            reasons=reasons,
            missing=missing,
            telemetry=telemetry,
        )
        self._check_threshold(
            metrics,
            canonical="loss_clip_frac_high",
            aliases=("loss/clip_frac_high", "clip_frac_high"),
            threshold=self.config.clip_frac_high_threshold,
            reasons=reasons,
            missing=missing,
            telemetry=telemetry,
        )
        self._check_entropy(
            metrics,
            reasons=reasons,
            missing=missing,
            telemetry=telemetry,
        )

        telemetry["fuse/triggered"] = 1.0 if reasons else 0.0
        telemetry["fuse/missing_metric_count"] = float(len(missing))
        if missing:
            telemetry["fuse/missing_metrics"] = ",".join(missing)
        return FuseDecision(
            triggered=bool(reasons),
            reasons=tuple(reasons),
            missing_metrics=tuple(missing),
            telemetry=telemetry,
        )

    def _check_threshold(
        self,
        metrics: dict[str, Any],
        *,
        canonical: str,
        aliases: tuple[str, ...],
        threshold: float,
        reasons: list[str],
        missing: list[str],
        telemetry: dict[str, float | str],
    ) -> None:
        found = _first_numeric(metrics, aliases)
        if found is None:
            missing.append(canonical)
            telemetry[f"fuse/missing/{canonical}"] = 1.0
            return
        key, value = found
        telemetry[f"fuse/value/{canonical}"] = value
        telemetry[f"fuse/threshold/{canonical}"] = threshold
        if value > threshold:
            reasons.append(f"{key}={value:g} > {threshold:g}")

    def _check_entropy(
        self,
        metrics: dict[str, Any],
        *,
        reasons: list[str],
        missing: list[str],
        telemetry: dict[str, float | str],
    ) -> None:
        found = _first_numeric(metrics, ("entropy", "loss/entropy"))
        if found is None:
            missing.append("entropy")
            telemetry["fuse/missing/entropy"] = 1.0
            return
        key, value = found
        telemetry["fuse/value/entropy"] = value
        history_len = len(self._entropy_history)
        telemetry["fuse/entropy_history_len"] = float(history_len)
        if history_len >= self.config.entropy_min_history:
            rolling = float(median(self._entropy_history))
            threshold = self.config.entropy_multiplier * rolling
            telemetry["fuse/rolling_median/entropy"] = rolling
            telemetry["fuse/threshold/entropy"] = threshold
            if value > threshold:
                reasons.append(
                    f"{key}={value:g} > {self.config.entropy_multiplier:g}x "
                    f"rolling_median={rolling:g}"
                )
        self._entropy_history.append(value)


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

    # Cosine anneal from start to end, inclusive.  This keeps the same zero-indexed
    # endpoint contract as linear_decay: step 0 == start, final step == end.
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return end + (start - end) * cosine


def normalize_lr_schedule(value: str) -> str:
    schedule = value.strip().lower()
    if schedule not in SUPPORTED_LR_SCHEDULES:
        supported = ", ".join(sorted(SUPPORTED_LR_SCHEDULES))
        raise ValueError(f"LR_SCHEDULE must be one of: {supported}")
    return schedule


def grad_guard_telemetry(
    config: GradGuardConfig,
    metrics: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Emit wrapper telemetry without clobbering ART-side grad guard metrics.

    The actual optimizer-step skip must run inside ART's Unsloth trainer, because
    Phase 6's wrapper only regains control after ``backend.train`` has already
    returned.  When the CUDA-side ART patch is installed, its metrics arrive in
    ``metrics`` and are preserved here.  When the patch is absent, enabled runs
    explicitly report ``skip_supported=0`` so Tier 0 cannot silently pretend the
    guard is active.
    """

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


def record_fuse_trigger(decision: FuseDecision, *, step: int) -> None:
    """Persist a small fuse status file when ``RUN_DIR`` is available."""

    run_dir = os.getenv("RUN_DIR")
    if not run_dir:
        return
    payload = {
        "status": "tier0_fuse_triggered",
        "step": step,
        "reasons": list(decision.reasons),
        "missing_metrics": list(decision.missing_metrics),
        "telemetry": decision.telemetry,
    }
    path = Path(run_dir) / "tier0_fuse_status.json"
    try:
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except OSError:
        return


def _first_numeric(metrics: dict[str, Any], aliases: tuple[str, ...]) -> tuple[str, float] | None:
    for key in aliases:
        value = metrics.get(key)
        if isinstance(value, bool):
            return key, float(value)
        if isinstance(value, (int, float)):
            return key, float(value)
    return None


__all__ = [
    "LR_SCHEDULE_COSINE_DECAY",
    "FuseDecision",
    "GradGuardConfig",
    "LRScheduleConfig",
    "TrainFuseConfig",
    "TrainFuseState",
    "compute_learning_rate",
    "grad_guard_telemetry",
    "normalize_lr_schedule",
    "record_fuse_trigger",
]
