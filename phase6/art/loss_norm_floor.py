"""Phase 6 S3-R2 F1 — env-gated **policy-only** mean-denominator floor (dev mirror).

Mirrors ``patches/art/phase6-s3r2-loss-norm-floor.patch`` so Dev can unit-test
and offline-diagnose without mutating the local ART checkout.

## Corrected diagnosis (do not trust older RCA wording blindly)

Inspected ART (``src/art/loss.py``, ``src/art/preprocessing/pack.py``,
unsloth backend) and T4-R step-14 skip evidence:

1. **``seq_len == 4096`` is pad width**, not proof the packing window is full.
2. **Policy loss** uses stock ``AlignedLossInputs.denominator`` then divides
   ``policy_loss.sum()`` by that value. **Entropy** reuses the same stock
   denominator; **KL** uses ``masked_mean``. Floors must apply **only** to the
   policy-loss division so entropy/KL/guard telemetry stay stock-scaled.
3. **Trajectory weights + singleton reduction** (weight ``1/N`` → pack
   mean-norm → token-mean) is the real normalization path.
4. T4-R skip assistant lengths overlap healthy ``completion_tokens``; length
   alone is not a Dev proof of the spike.

## N_norm framing

``DEFAULT_LOSS_NORM_N = 512`` is an **F1-V candidate starting value**, not the
observed T4-R assistant-token P50 (~160 among skips / ~180 step means) and not
a claim that the 16.4 pre-clip outlier falls under the guard floor. CUDA F1-V
owns acceptance of grad_norm effect; Dev only ships the gated patch + offline
scale table.

Flag: ``PHASE6_LOSS_NORM_FLOOR=1`` (default off).
Optional: ``PHASE6_LOSS_NORM_N`` (default 512) policy-only floor.
"""

from __future__ import annotations

import os
from typing import Any, Literal

DEFAULT_LOSS_NORM_N = 512.0
ENV_LOSS_NORM_FLOOR = "PHASE6_LOSS_NORM_FLOOR"
ENV_LOSS_NORM_N = "PHASE6_LOSS_NORM_N"

# Documented framing for reports / CUDA handoff (not a statistical P50).
N_NORM_RATIONALE = (
    "DEFAULT_LOSS_NORM_N=512 is an F1-V candidate starting point "
    "(Dr.GRPO-style constant scale larger than short singleton assistant "
    "masks). It is NOT the observed T4-R assistant-token P50 (~160 skips / "
    "~180 step-mean completion_tokens) and is NOT Dev proof that the 16.4 "
    "grad_norm outlier projects under the guard abs floor of 2.0. CUDA F1-V "
    "must accept or retune PHASE6_LOSS_NORM_N."
)


def env_bool(name: str, default: bool = False) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return float(default)
    return float(raw)


def loss_norm_floor_enabled() -> bool:
    """Return whether the Phase 6 policy-loss floor is active (default off)."""

    return env_bool(ENV_LOSS_NORM_FLOOR, False)


def loss_norm_n() -> float:
    """Return the configured policy-only denominator floor N_norm (> 0)."""

    value = env_float(ENV_LOSS_NORM_N, DEFAULT_LOSS_NORM_N)
    if value <= 0:
        raise ValueError(f"{ENV_LOSS_NORM_N} must be positive, got {value}")
    return float(value)


def stock_denominator(
    mask_sum: float,
    *,
    reduction: Literal["mean", "sum"] = "mean",
) -> float:
    """Mirror stock ``AlignedLossInputs.denominator`` (never floored)."""

    if reduction == "sum":
        return 1.0
    if reduction != "mean":
        raise ValueError(f"unsupported reduction={reduction!r}")
    return float(mask_sum) + 1e-18


def policy_denominator(
    mask_sum: float,
    *,
    reduction: Literal["mean", "sum"] = "mean",
    enabled: bool | None = None,
    n_norm: float | None = None,
) -> float:
    """Policy-loss mean denominator with optional floor (entropy stays stock).

    When enabled and ``reduction=="mean"``: ``max(stock, N_norm)``.
    Entropy/KL callers must use :func:`stock_denominator` / stock
    ``masked_mean`` only.
    """

    stock = stock_denominator(mask_sum, reduction=reduction)
    if reduction == "sum":
        return stock
    use_floor = loss_norm_floor_enabled() if enabled is None else bool(enabled)
    if not use_floor:
        return stock
    floor = float(loss_norm_n() if n_norm is None else n_norm)
    if floor <= 0:
        raise ValueError(f"n_norm must be positive, got {floor}")
    return max(stock, floor + 1e-18)


# Backward-compatible name used by earlier F1 tests (policy path only).
def effective_denominator(
    mask_sum: float,
    *,
    reduction: str = "mean",
    enabled: bool | None = None,
    n_norm: float | None = None,
) -> float:
    """Alias of :func:`policy_denominator` (policy path; not entropy)."""

    if reduction not in {"mean", "sum"}:
        raise ValueError(f"unsupported reduction={reduction!r}")
    return policy_denominator(
        mask_sum,
        reduction=reduction,  # type: ignore[arg-type]
        enabled=enabled,
        n_norm=n_norm,
    )


def loss_scale_factor(
    mask_sum: float,
    *,
    enabled: bool | None = None,
    n_norm: float | None = None,
) -> float:
    """Multiplicative factor applied to mean-reduced **policy** loss by the floor.

    Equals ``stock / policy_denom`` when enabled, else ``1.0``. Entropy scale
    is always ``1.0`` under this design (stock denom only).
    """

    mask = float(mask_sum)
    if mask <= 0:
        return 1.0
    stock = stock_denominator(mask, reduction="mean")
    floored = policy_denominator(mask, enabled=enabled, n_norm=n_norm)
    return stock / floored


def entropy_scale_factor(
    mask_sum: float,
    *,
    enabled: bool | None = None,
    n_norm: float | None = None,
) -> float:
    """Always 1.0: entropy keeps stock denominator regardless of the floor flag."""

    del mask_sum, enabled, n_norm  # API symmetry with policy scale
    return 1.0


def diagnose_skip_batch_scales(
    assistant_tokens: list[float],
    *,
    n_norm: float = DEFAULT_LOSS_NORM_N,
) -> list[dict[str, Any]]:
    """Offline table: stock vs policy-floored scale for skip-batch lengths."""

    rows: list[dict[str, Any]] = []
    for n in assistant_tokens:
        # Causal shift drops one position in the aligned mask; mirror that.
        mask_sum = max(float(n) - 1.0, 1.0)
        stock = stock_denominator(mask_sum)
        policy = policy_denominator(mask_sum, enabled=True, n_norm=n_norm)
        rows.append(
            {
                "assistant_tokens": float(n),
                "approx_shifted_mask_sum": mask_sum,
                "stock_denominator": stock,
                "policy_floored_denominator": policy,
                # legacy key kept for existing diagnostic consumers
                "floored_denominator": policy,
                "policy_loss_scale_factor": stock / policy,
                "loss_scale_factor": stock / policy,
                "entropy_scale_factor": 1.0,
                "n_norm": float(n_norm),
                "n_norm_rationale": N_NORM_RATIONALE,
            }
        )
    return rows


__all__ = [
    "DEFAULT_LOSS_NORM_N",
    "ENV_LOSS_NORM_FLOOR",
    "ENV_LOSS_NORM_N",
    "N_NORM_RATIONALE",
    "diagnose_skip_batch_scales",
    "effective_denominator",
    "entropy_scale_factor",
    "env_bool",
    "env_float",
    "loss_norm_floor_enabled",
    "loss_norm_n",
    "loss_scale_factor",
    "policy_denominator",
    "stock_denominator",
]
