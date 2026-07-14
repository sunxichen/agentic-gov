"""Variance-aware train scenario sampling for Phase 6 GRPO.

The disabled path intentionally delegates to the legacy cyclic sampler so the
feature flag is a strict no-op unless enabled.  The enabled path samples whole
Phase 6 sampling units (canonical/naturalized pairs stay together) from a small
mixture: targeted trainable buckets, reduced/natural baseline, and explicit
boundary canaries.

When ``learnability_pool_enabled`` is True (Phase 6 Tier 1 T3), the sampler
uses a separate selection path that allocates per-step budget across
learnability buckets (80/10/10: learnable / easy canary / curriculum bridge).
In this mode Escalate buckets receive formal ``bucket_weights`` (no longer
baseline-excluded) and boundary canaries are regular weighted buckets (no
longer periodic probes).
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from phase6.art.learnability_pool import (
    CURRICULUM_BRIDGE,
    EASY,
    LEARNABLE,
)
from phase6.art.rl_task_pool import RLTaskScenario, sampling_unit_key, sampling_units_for_phase6

type BucketKey = tuple[str, str]


@dataclass(frozen=True, slots=True)
class ScenarioSamplerConfig:
    variance_aware: bool = False
    target_fraction: float = 0.0
    baseline_mode: str = "natural"  # natural | reduced_zero_signal
    bucket_weights: dict[BucketKey, float] = field(default_factory=dict)
    baseline_excluded_buckets: frozenset[BucketKey] = frozenset()
    boundary_canary_interval_steps: int = 0
    boundary_canary_buckets: tuple[BucketKey, ...] = ()
    seed: int = 20260609
    # Phase 6 Tier 1 T3 — learnability pool
    learnability_pool_enabled: bool = False
    learnability_bucket_by_unit_key: dict[str, str] = field(default_factory=dict)
    learnable_fraction: float = 0.8
    easy_canary_fraction: float = 0.1
    curriculum_bridge_fraction: float = 0.1


def select_train_step_scenarios(
    scenarios: Sequence[RLTaskScenario],
    *,
    step: int,
    groups_per_step: int,
    config: ScenarioSamplerConfig,
) -> list[RLTaskScenario]:
    """Select train scenarios for one GRPO step.

    ``variance_aware=False`` (and ``learnability_pool_enabled=False``) is
    exactly the legacy cyclic selection.  Learnability-pool mode takes
    precedence over variance-aware mode when both are set.

    Enabled mode treats a sampling unit as indivisible; if a unit does not fit
    the remaining per-step scenario budget, it is skipped rather than split.
    """

    if config.learnability_pool_enabled:
        return _select_learnability_step_scenarios(
            scenarios,
            step=step,
            groups_per_step=groups_per_step,
            config=config,
        )
    if not config.variance_aware:
        return natural_cyclic_select(scenarios, step=step, groups_per_step=groups_per_step)
    if not scenarios or groups_per_step <= 0:
        return []

    units = [unit for unit in sampling_units_for_phase6(scenarios) if unit]
    if not units:
        return []

    rng = random.Random(config.seed + step)
    selected: list[list[RLTaskScenario]] = []
    selected_keys: set[str] = set()
    selected_count = 0

    canary_budget = (
        1
        if config.boundary_canary_interval_steps > 0
        and config.boundary_canary_buckets
        and step % config.boundary_canary_interval_steps == 0
        else 0
    )
    target_budget = max(0, min(groups_per_step, round(groups_per_step * config.target_fraction)))
    baseline_budget = max(0, groups_per_step - target_budget - canary_budget)

    bucket_units = _bucket_unit_index(units)

    selected_count = _select_weighted_target_units(
        bucket_units=bucket_units,
        weights=config.bucket_weights,
        step=step,
        rng=rng,
        budget=target_budget,
        groups_per_step=groups_per_step,
        selected=selected,
        selected_keys=selected_keys,
        selected_count=selected_count,
    )

    baseline_pool = units
    if config.baseline_mode == "reduced_zero_signal":
        baseline_pool = [
            unit
            for unit in units
            if not _unit_is_only_excluded_bucket(unit, config.baseline_excluded_buckets)
        ]
    elif config.baseline_mode != "natural":
        raise ValueError(f"unsupported baseline_mode={config.baseline_mode!r}")

    selected_count = _select_cyclic_units(
        baseline_pool,
        step=step,
        budget=baseline_budget,
        groups_per_step=groups_per_step,
        selected=selected,
        selected_keys=selected_keys,
        selected_count=selected_count,
    )

    if canary_budget:
        canary_idx = (step // config.boundary_canary_interval_steps) % len(
            config.boundary_canary_buckets
        )
        canary_bucket = config.boundary_canary_buckets[canary_idx]
        selected_count = _select_cyclic_units(
            bucket_units.get(canary_bucket, []),
            step=step,
            budget=canary_budget,
            groups_per_step=groups_per_step,
            selected=selected,
            selected_keys=selected_keys,
            selected_count=selected_count,
        )

    # Underflow fill: prefer reduced baseline, then fall back to natural units.
    remaining = groups_per_step - selected_count
    if remaining > 0:
        selected_count = _select_cyclic_units(
            baseline_pool,
            step=step + 1,
            budget=remaining,
            groups_per_step=groups_per_step,
            selected=selected,
            selected_keys=selected_keys,
            selected_count=selected_count,
        )
    remaining = groups_per_step - selected_count
    if remaining > 0 and baseline_pool is not units:
        _select_cyclic_units(
            units,
            step=step + 2,
            budget=remaining,
            groups_per_step=groups_per_step,
            selected=selected,
            selected_keys=selected_keys,
            selected_count=selected_count,
        )

    rng.shuffle(selected)
    flattened = [scenario for unit in selected for scenario in unit]
    return flattened[:groups_per_step]


def natural_cyclic_select(
    scenarios: Sequence[RLTaskScenario],
    *,
    step: int,
    groups_per_step: int,
) -> list[RLTaskScenario]:
    """Legacy natural cyclic selection used before Step 2 sampler."""

    if not scenarios or groups_per_step <= 0:
        return []
    start = (step * groups_per_step) % len(scenarios)
    return [scenarios[(start + idx) % len(scenarios)] for idx in range(groups_per_step)]


def selected_bucket_metrics(batch: Sequence[RLTaskScenario]) -> dict[str, float]:
    """Return sampler selected-group counts by terminal bucket."""

    counts = Counter(bucket_key(scenario) for scenario in batch)
    metrics: dict[str, float] = {}
    for (task_type, expected), count in sorted(counts.items()):
        metrics[f"sampler/bucket/{task_type}/{expected}/selected_groups"] = float(count)
    return metrics


def sampler_config_metrics(config: ScenarioSamplerConfig) -> dict[str, float]:
    """Return numeric sampler config values suitable for W&B/history logging."""

    metrics: dict[str, float] = {
        "sampler/variance_aware_enabled": 1.0 if config.variance_aware else 0.0,
        "sampler/target_fraction": float(config.target_fraction),
        "sampler/boundary_canary_interval_steps": float(config.boundary_canary_interval_steps),
        "sampler/learnability_pool_enabled": 1.0 if config.learnability_pool_enabled else 0.0,
        "sampler/learnable_fraction": float(config.learnable_fraction),
        "sampler/easy_canary_fraction": float(config.easy_canary_fraction),
        "sampler/curriculum_bridge_fraction": float(config.curriculum_bridge_fraction),
    }
    return metrics


def bucket_key(scenario: RLTaskScenario) -> BucketKey:
    return (scenario.task_type or "unknown", scenario.expected_terminal_action or "unknown")


def parse_bucket_weights(value: str | None) -> dict[BucketKey, float]:
    """Parse ``task_type|Expected=weight,...`` env strings."""

    if value is None or not value.strip():
        return {}
    out: dict[BucketKey, float] = {}
    for part in value.split(","):
        raw = part.strip()
        if not raw:
            continue
        key_text, sep, weight_text = raw.partition("=")
        if not sep:
            raise ValueError(f"bucket weight entry missing '=': {raw!r}")
        out[_parse_bucket_key(key_text)] = float(weight_text)
    return out


def parse_bucket_list(value: str | None) -> tuple[BucketKey, ...]:
    """Parse ``task_type|Expected,task_type|Expected`` env strings."""

    if value is None or not value.strip():
        return ()
    return tuple(_parse_bucket_key(part.strip()) for part in value.split(",") if part.strip())


def _parse_bucket_key(text: str) -> BucketKey:
    task_type, sep, expected = text.partition("|")
    if not sep or not task_type.strip() or not expected.strip():
        raise ValueError(f"bucket key must be 'task_type|expected': {text!r}")
    return (task_type.strip(), expected.strip())


def _bucket_unit_index(
    units: Sequence[Sequence[RLTaskScenario]],
) -> dict[BucketKey, list[list[RLTaskScenario]]]:
    index: dict[BucketKey, list[list[RLTaskScenario]]] = defaultdict(list)
    for unit in units:
        for bucket in {bucket_key(scenario) for scenario in unit}:
            index[bucket].append(list(unit))
    return dict(index)


def _select_weighted_target_units(
    *,
    bucket_units: dict[BucketKey, list[list[RLTaskScenario]]],
    weights: dict[BucketKey, float],
    step: int,
    rng: random.Random,
    budget: int,
    groups_per_step: int,
    selected: list[list[RLTaskScenario]],
    selected_keys: set[str],
    selected_count: int,
) -> int:
    positive = [(bucket, weight) for bucket, weight in weights.items() if weight > 0]
    if budget <= 0 or not positive:
        return selected_count
    total_weight = sum(weight for _bucket, weight in positive)
    attempts = budget * max(4, len(positive) * 2)
    for slot in range(attempts):
        if selected_count >= budget:
            break
        pick = rng.random() * total_weight
        cumulative = 0.0
        bucket = positive[-1][0]
        for candidate_bucket, weight in positive:
            cumulative += weight
            if pick <= cumulative:
                bucket = candidate_bucket
                break
        candidates = bucket_units.get(bucket, [])
        if not candidates:
            continue
        start = (step * budget + slot) % len(candidates)
        selected_count = _select_first_fitting_unit(
            candidates,
            start=start,
            limit=budget,
            groups_per_step=groups_per_step,
            selected=selected,
            selected_keys=selected_keys,
            selected_count=selected_count,
        )
    return selected_count


def _select_cyclic_units(
    units: Sequence[Sequence[RLTaskScenario]],
    *,
    step: int,
    budget: int,
    groups_per_step: int,
    selected: list[list[RLTaskScenario]],
    selected_keys: set[str],
    selected_count: int,
) -> int:
    if budget <= 0 or not units:
        return selected_count
    start = (step * max(1, budget)) % len(units)
    target_count = min(groups_per_step, selected_count + budget)
    for offset in range(len(units)):
        if selected_count >= target_count:
            break
        selected_count = _select_first_fitting_unit(
            units,
            start=start + offset,
            limit=target_count,
            groups_per_step=groups_per_step,
            selected=selected,
            selected_keys=selected_keys,
            selected_count=selected_count,
        )
    return selected_count


def _select_first_fitting_unit(
    units: Sequence[Sequence[RLTaskScenario]],
    *,
    start: int,
    limit: int,
    groups_per_step: int,
    selected: list[list[RLTaskScenario]],
    selected_keys: set[str],
    selected_count: int,
) -> int:
    if not units:
        return selected_count
    for offset in range(len(units)):
        unit = list(units[(start + offset) % len(units)])
        key = sampling_unit_key(unit[0])
        if key in selected_keys:
            continue
        if selected_count >= limit or selected_count + len(unit) > groups_per_step:
            continue
        selected.append(unit)
        selected_keys.add(key)
        return selected_count + len(unit)
    return selected_count


def _unit_is_only_excluded_bucket(
    unit: Sequence[RLTaskScenario], excluded: frozenset[BucketKey]
) -> bool:
    if not unit or not excluded:
        return False
    return all(bucket_key(scenario) in excluded for scenario in unit)


# ---------------------------------------------------------------------------
# Learnability pool selection path (Phase 6 Tier 1 T3)
# ---------------------------------------------------------------------------


def _select_learnability_step_scenarios(
    scenarios: Sequence[RLTaskScenario],
    *,
    step: int,
    groups_per_step: int,
    config: ScenarioSamplerConfig,
) -> list[RLTaskScenario]:
    """Select scenarios for one step using learnability-bucket proportional allocation.

    Allocates per-step budget across three learnability buckets (learnable /
    easy canary / curriculum bridge) according to the configured fractions.
    Within each bucket, weighted selection is applied if ``bucket_weights``
    is set, followed by cyclic fill.  Escalate buckets are formal weighted
    buckets (not baseline-excluded); boundary canaries are regular buckets
    (not periodic probes).
    """

    if not scenarios or groups_per_step <= 0:
        return []

    units = [unit for unit in sampling_units_for_phase6(scenarios) if unit]
    if not units:
        return []

    bucket_map = config.learnability_bucket_by_unit_key
    units_by_learn: dict[str, list[list[RLTaskScenario]]] = {
        LEARNABLE: [],
        EASY: [],
        CURRICULUM_BRIDGE: [],
    }
    for unit in units:
        key = sampling_unit_key(unit[0])
        learn_bucket = bucket_map.get(key, CURRICULUM_BRIDGE)
        units_by_learn.setdefault(learn_bucket, []).append(list(unit))

    rng = random.Random(config.seed + step)

    f_l = config.learnable_fraction
    f_e = config.easy_canary_fraction
    f_c = config.curriculum_bridge_fraction
    total_f = f_l + f_e + f_c
    if total_f <= 0:
        f_l = f_e = f_c = 1.0 / 3.0
    else:
        f_l, f_e, f_c = f_l / total_f, f_e / total_f, f_c / total_f

    learnable_budget = max(0, round(groups_per_step * f_l))
    easy_budget = max(0, round(groups_per_step * f_e))
    curriculum_budget = max(0, groups_per_step - learnable_budget - easy_budget)

    selected: list[list[RLTaskScenario]] = []
    selected_keys: set[str] = set()
    selected_count = 0

    for learn_bucket, budget in (
        (LEARNABLE, learnable_budget),
        (EASY, easy_budget),
        (CURRICULUM_BRIDGE, curriculum_budget),
    ):
        pool = units_by_learn.get(learn_bucket, [])
        if not pool or budget <= 0:
            continue

        # Track per-bucket selection so weighted + cyclic fill share the
        # same per-bucket budget, not the global selected_count.
        bucket_start = selected_count
        absolute_limit = bucket_start + budget

        # Weighted selection within this learnability bucket.
        selected_count = _select_weighted_target_units(
            bucket_units=_bucket_unit_index(pool),
            weights=config.bucket_weights,
            step=step,
            rng=rng,
            budget=absolute_limit,
            groups_per_step=groups_per_step,
            selected=selected,
            selected_keys=selected_keys,
            selected_count=selected_count,
        )
        # Cyclic fill from the remaining pool using per-bucket remaining budget.
        bucket_selected = selected_count - bucket_start
        remaining_budget = max(0, budget - bucket_selected)
        if remaining_budget > 0:
            selected_count = _select_cyclic_units(
                pool,
                step=step,
                budget=remaining_budget,
                groups_per_step=groups_per_step,
                selected=selected,
                selected_keys=selected_keys,
                selected_count=selected_count,
            )

    # Underflow fill from any remaining units.
    remaining = groups_per_step - selected_count
    if remaining > 0:
        all_remaining = [unit for unit in units if sampling_unit_key(unit[0]) not in selected_keys]
        selected_count = _select_cyclic_units(
            all_remaining,
            step=step + 1,
            budget=remaining,
            groups_per_step=groups_per_step,
            selected=selected,
            selected_keys=selected_keys,
            selected_count=selected_count,
        )

    rng.shuffle(selected)
    flattened = [scenario for unit in selected for scenario in unit]
    return flattened[:groups_per_step]


__all__ = [
    "BucketKey",
    "ScenarioSamplerConfig",
    "bucket_key",
    "natural_cyclic_select",
    "parse_bucket_list",
    "parse_bucket_weights",
    "sampler_config_metrics",
    "select_train_step_scenarios",
    "selected_bucket_metrics",
]
