"""Phase 6 Tier 1 learnability pool loading and composition (T3).

Consumes T1's learnability sidecar JSONL, joins by exact task_id, buckets
contrast-pair sampling units by learnability, and composes a deterministic
80/10/10 pool (learnable / easy canary / curriculum bridge).

The feature is disabled by default.  When disabled, the legacy pool loading
and sampler path is unchanged.

Pure-function seams exposed for S3's one-step CUDA smoke packet:

* :func:`parse_sidecar_row` — validate one JSONL row.
* :func:`load_learnability_sidecar` — load + validate a sidecar file.
* :func:`unit_learnability_bucket` — pair-safe bucket for one sampling unit.
* :func:`bucket_sampling_units` — bucket all units from a scenario list.
* :func:`compose_learnability_pool` — deterministic 80/10/10 composition.
* :func:`learnability_pool_metadata` — metadata dict for logs / run reports.
* :func:`selected_learnability_metrics` — per-bucket selected-group counts.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from phase6.art.rl_task_pool import RLTaskScenario, sampling_unit_key, sampling_units_for_phase6

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

LEARNABLE = "learnable"
EASY = "easy"
TOO_HARD = "too_hard"
CURRICULUM_BRIDGE = "curriculum_bridge"

VALID_LEARNABILITY_BUCKETS: frozenset[str] = frozenset({LEARNABLE, EASY, TOO_HARD})

DEFAULT_LEARNABLE_FRACTION = 0.8
DEFAULT_EASY_CANARY_FRACTION = 0.1
DEFAULT_CURRICULUM_BRIDGE_FRACTION = 0.1
DEFAULT_FRACTIONS: tuple[float, float, float] = (
    DEFAULT_LEARNABLE_FRACTION,
    DEFAULT_EASY_CANARY_FRACTION,
    DEFAULT_CURRICULUM_BRIDGE_FRACTION,
)

POOL_VERSION_PREFIX = "learnability-v1"

# Required fields on every sidecar row (T1 contract / spec D3).
_REQUIRED_ROW_FIELDS: frozenset[str] = frozenset(
    {
        "task_id",
        "task_type",
        "expected_terminal_action",
        "k",
        "success_count",
        "pass_rate",
        "learnability_bucket",
        "pass_criterion",
        "probe_checkpoint",
        "probe_date",
    }
)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SidecarError(ValueError):
    """Raised when the sidecar is missing, malformed, or has insufficient coverage."""


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SidecarRow:
    """One validated learnability sidecar row (spec D3)."""

    task_id: str
    task_type: str
    expected_terminal_action: str
    k: int
    success_count: int
    pass_rate: float
    learnability_bucket: str
    pass_criterion: str
    probe_checkpoint: str
    probe_date: str
    sampling_params: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LearnabilitySidecar:
    """Loaded sidecar with metadata for pool versioning and traceability."""

    rows: dict[str, SidecarRow]
    path: Path
    file_hash: str
    probe_checkpoint: str
    probe_date: str
    pass_criterion: str
    pool_version: str
    sampling_params: dict[str, Any] | None = None

    def get(self, task_id: str) -> SidecarRow | None:
        return self.rows.get(task_id)

    @property
    def task_ids(self) -> frozenset[str]:
        return frozenset(self.rows)


@dataclass(frozen=True, slots=True)
class LearnabilityPoolConfig:
    """Configuration for the learnability pool feature.

    Defaults keep the feature off.  When ``enabled`` is False, all pool-loading
    and sampler code paths behave exactly as before.
    """

    enabled: bool = False
    sidecar_path: Path | None = None
    learnable_fraction: float = DEFAULT_LEARNABLE_FRACTION
    easy_canary_fraction: float = DEFAULT_EASY_CANARY_FRACTION
    curriculum_bridge_fraction: float = DEFAULT_CURRICULUM_BRIDGE_FRACTION
    require_full_coverage: bool = True
    allow_legacy_fallback: bool = False
    seed: int = 20260609


@dataclass(frozen=True, slots=True)
class LearnabilityPool:
    """The composed pool split into three learnability sub-pools.

    ``all_scenarios`` is the concatenation of the three sub-pools in a stable
    order: learnable first, then easy canary, then curriculum bridge.  Within
    each sub-pool, scenarios preserve their original relative order.
    """

    learnable: list[RLTaskScenario]
    easy_canary: list[RLTaskScenario]
    curriculum_bridge: list[RLTaskScenario]
    bucket_by_unit_key: dict[str, str]
    sidecar: LearnabilitySidecar | None
    config: LearnabilityPoolConfig
    observed_counts: dict[str, int] = field(default_factory=dict)
    observed_fractions: dict[str, float] = field(default_factory=dict)
    pool_version: str = ""

    @property
    def all_scenarios(self) -> list[RLTaskScenario]:
        return [*self.learnable, *self.easy_canary, *self.curriculum_bridge]


# ---------------------------------------------------------------------------
# Pure-function seams
# ---------------------------------------------------------------------------


def sidecar_file_hash(path: Path) -> str:
    """SHA-256 hex digest of the sidecar file content."""

    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_sidecar_row(raw: dict[str, Any]) -> SidecarRow:
    """Parse and strictly validate one sidecar JSONL row.

    Raises :class:`SidecarError` on any missing, malformed, or inconsistent
    field.  Never silently coerces types.
    """

    if not isinstance(raw, dict):
        raise SidecarError(f"sidecar row is not a JSON object: {type(raw).__name__}")

    missing = _REQUIRED_ROW_FIELDS - set(raw)
    if missing:
        raise SidecarError(f"sidecar row missing required fields: {sorted(missing)}")

    task_id = raw["task_id"]
    if not isinstance(task_id, str) or not task_id:
        raise SidecarError(f"sidecar row task_id must be a non-empty string, got {task_id!r}")

    task_type = raw["task_type"]
    if not isinstance(task_type, str) or not task_type:
        raise SidecarError(f"sidecar row task_id={task_id!r} task_type must be a non-empty string")

    expected_terminal = raw["expected_terminal_action"]
    if not isinstance(expected_terminal, str) or not expected_terminal:
        raise SidecarError(
            f"sidecar row task_id={task_id!r} expected_terminal_action must be non-empty"
        )

    k = raw["k"]
    if type(k) is not int:
        raise SidecarError(
            f"sidecar row task_id={task_id!r} k must be an int, got {type(k).__name__}"
        )
    if k < 1:
        raise SidecarError(f"sidecar row task_id={task_id!r} k must be >= 1, got {k}")

    success_count = raw["success_count"]
    if type(success_count) is not int:
        raise SidecarError(
            f"sidecar row task_id={task_id!r} success_count must be an int, "
            f"got {type(success_count).__name__}"
        )
    if success_count < 0 or success_count > k:
        raise SidecarError(
            f"sidecar row task_id={task_id!r} success_count must be in [0, k={k}], "
            f"got {success_count}"
        )

    pass_rate = raw["pass_rate"]
    if not isinstance(pass_rate, (int, float)) or isinstance(pass_rate, bool):
        raise SidecarError(
            f"sidecar row task_id={task_id!r} pass_rate must be numeric, "
            f"got {type(pass_rate).__name__}"
        )
    pass_rate_f = float(pass_rate)

    # Validate pass_rate == success_count / k (floating-point tolerance).
    expected_rate = success_count / k
    if abs(pass_rate_f - expected_rate) > 1e-9:
        raise SidecarError(
            f"sidecar row task_id={task_id!r} pass_rate={pass_rate_f!r} does not match "
            f"success_count/k={success_count}/{k}={expected_rate!r}"
        )

    bucket = raw["learnability_bucket"]
    if not isinstance(bucket, str) or bucket not in VALID_LEARNABILITY_BUCKETS:
        raise SidecarError(
            f"sidecar row task_id={task_id!r} learnability_bucket must be one of "
            f"{sorted(VALID_LEARNABILITY_BUCKETS)}, got {bucket!r}"
        )

    # Validate bucket consistency with success_count / k.
    expected_bucket: str
    if success_count == k:
        expected_bucket = EASY
    elif success_count == 0:
        expected_bucket = TOO_HARD
    else:
        expected_bucket = LEARNABLE
    if bucket != expected_bucket:
        raise SidecarError(
            f"sidecar row task_id={task_id!r} learnability_bucket={bucket!r} is inconsistent "
            f"with success_count={success_count}, k={k} (expected {expected_bucket!r})"
        )

    pass_criterion = raw["pass_criterion"]
    if not isinstance(pass_criterion, str) or not pass_criterion:
        raise SidecarError(f"sidecar row task_id={task_id!r} pass_criterion must be non-empty")

    probe_checkpoint = raw["probe_checkpoint"]
    if not isinstance(probe_checkpoint, str) or not probe_checkpoint:
        raise SidecarError(f"sidecar row task_id={task_id!r} probe_checkpoint must be non-empty")

    probe_date = raw["probe_date"]
    if not isinstance(probe_date, str) or not probe_date:
        raise SidecarError(f"sidecar row task_id={task_id!r} probe_date must be non-empty")

    sampling_params = raw.get("sampling_params")
    if sampling_params is not None and not isinstance(sampling_params, dict):
        raise SidecarError(
            f"sidecar row task_id={task_id!r} sampling_params must be a dict or absent, "
            f"got {type(sampling_params).__name__}"
        )

    return SidecarRow(
        task_id=task_id,
        task_type=task_type,
        expected_terminal_action=expected_terminal,
        k=k,
        success_count=success_count,
        pass_rate=pass_rate_f,
        learnability_bucket=bucket,
        pass_criterion=pass_criterion,
        probe_checkpoint=probe_checkpoint,
        probe_date=probe_date,
        sampling_params=sampling_params,
    )


def load_learnability_sidecar(path: Path) -> LearnabilitySidecar:
    """Load and strictly validate a T1 learnability sidecar JSONL file.

    Every row is validated via :func:`parse_sidecar_row`.  Probe metadata
    (checkpoint, date, pass_criterion) must be consistent across all rows.
    Duplicate task_ids are rejected.
    """

    if not path.exists():
        raise SidecarError(f"sidecar file not found: {path}")
    if not path.is_file():
        raise SidecarError(f"sidecar path is not a file: {path}")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise SidecarError(f"sidecar file is empty: {path}")

    rows: dict[str, SidecarRow] = {}
    probe_checkpoint: str | None = None
    probe_date: str | None = None
    pass_criterion: str | None = None
    sampling_params: dict[str, Any] | None = None

    for line_no, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            raw = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise SidecarError(f"sidecar {path} line {line_no}: invalid JSON: {exc}") from exc
        row = parse_sidecar_row(raw)
        if row.task_id in rows:
            raise SidecarError(f"sidecar {path} duplicate task_id={row.task_id!r}")
        rows[row.task_id] = row

        if probe_checkpoint is None:
            probe_checkpoint = row.probe_checkpoint
            probe_date = row.probe_date
            pass_criterion = row.pass_criterion
            sampling_params = row.sampling_params
        else:
            if row.probe_checkpoint != probe_checkpoint:
                raise SidecarError(
                    f"sidecar {path} inconsistent probe_checkpoint: "
                    f"{probe_checkpoint!r} vs {row.probe_checkpoint!r}"
                )
            if row.probe_date != probe_date:
                raise SidecarError(
                    f"sidecar {path} inconsistent probe_date: {probe_date!r} vs {row.probe_date!r}"
                )
            if row.pass_criterion != pass_criterion:
                raise SidecarError(
                    f"sidecar {path} inconsistent pass_criterion: "
                    f"{pass_criterion!r} vs {row.pass_criterion!r}"
                )
            if row.sampling_params != sampling_params:
                raise SidecarError(
                    f"sidecar {path} inconsistent sampling_params: "
                    f"{sampling_params!r} vs {row.sampling_params!r}"
                )

    if not rows:
        raise SidecarError(f"sidecar file has no valid rows: {path}")

    assert probe_checkpoint is not None
    assert probe_date is not None
    assert pass_criterion is not None

    file_hash = sidecar_file_hash(path)
    pool_version = f"{POOL_VERSION_PREFIX}-{file_hash[:12]}"

    return LearnabilitySidecar(
        rows=rows,
        path=path,
        file_hash=file_hash,
        probe_checkpoint=probe_checkpoint,
        probe_date=probe_date,
        pass_criterion=pass_criterion,
        pool_version=pool_version,
        sampling_params=sampling_params,
    )


def unit_learnability_bucket(
    unit: Sequence[RLTaskScenario],
    sidecar: LearnabilitySidecar,
    *,
    require_coverage: bool = True,
) -> str:
    """Determine the learnability bucket for one pair-safe sampling unit.

    Rule (spec D6): if **any** scenario in the unit is ``learnable``, the
    whole unit is ``learnable``.  If all scenarios are ``easy``, the unit is
    ``easy``.  Otherwise (all too_hard, or mixed easy+too_hard without any
    learnable) the unit is ``too_hard`` (→ curriculum bridge).

    When ``require_coverage`` is True, a scenario whose task_id is absent from
    the sidecar raises :class:`SidecarError`.

    Sidecar row ``task_type`` and ``expected_terminal_action`` are validated
    against the scenario's fields to detect join corruption.
    """

    buckets: set[str] = set()
    for scenario in unit:
        row = sidecar.get(scenario.task_id)
        if row is None:
            if require_coverage:
                raise SidecarError(
                    f"task_id={scenario.task_id!r} not found in sidecar; "
                    "use allow_legacy_fallback=True for explicit legacy-pool fallback"
                )
            # When coverage is not required, missing tasks are filtered
            # upstream by filter_covered_scenarios.  This branch should not
            # be reached in normal operation; treat as too_hard defensively.
            buckets.add(TOO_HARD)
        else:
            # Validate join consistency: sidecar row must match scenario.
            if row.task_type != scenario.task_type:
                raise SidecarError(
                    f"task_id={scenario.task_id!r} sidecar task_type={row.task_type!r} "
                    f"does not match scenario task_type={scenario.task_type!r}"
                )
            if row.expected_terminal_action != (scenario.expected_terminal_action or ""):
                raise SidecarError(
                    f"task_id={scenario.task_id!r} sidecar expected_terminal_action="
                    f"{row.expected_terminal_action!r} does not match scenario "
                    f"expected_terminal_action={scenario.expected_terminal_action!r}"
                )
            buckets.add(row.learnability_bucket)

    if LEARNABLE in buckets:
        return LEARNABLE
    if buckets == {EASY}:
        return EASY
    return TOO_HARD


def bucket_sampling_units(
    scenarios: Sequence[RLTaskScenario],
    sidecar: LearnabilitySidecar,
    *,
    require_coverage: bool = True,
) -> tuple[dict[str, list[list[RLTaskScenario]]], dict[str, str]]:
    """Bucket all pair-safe sampling units by learnability.

    Returns a tuple of ``(units_by_bucket, bucket_by_unit_key)`` where
    ``units_by_bucket`` maps each learnability bucket to a list of sampling
    units (each unit is a list of scenarios), and ``bucket_by_unit_key`` maps
    each ``sampling_unit_key`` to its assigned bucket.
    """

    units = sampling_units_for_phase6(scenarios)
    units_by_bucket: dict[str, list[list[RLTaskScenario]]] = {
        LEARNABLE: [],
        EASY: [],
        TOO_HARD: [],
    }
    bucket_by_unit_key: dict[str, str] = {}
    for unit in units:
        if not unit:
            continue
        bucket = unit_learnability_bucket(unit, sidecar, require_coverage=require_coverage)
        key = sampling_unit_key(unit[0])
        units_by_bucket[bucket].append(list(unit))
        bucket_by_unit_key[key] = bucket
    return units_by_bucket, bucket_by_unit_key


def compose_learnability_pool(
    units_by_bucket: dict[str, list[list[RLTaskScenario]]],
    *,
    target_size: int | None,
    fractions: tuple[float, float, float],
    seed: int,
) -> dict[str, list[RLTaskScenario]]:
    """Compose a deterministic 80/10/10 pool from bucketed sampling units.

    When ``target_size`` is None, all units are included (the observed
    composition reflects the data).  When ``target_size`` is set, units are
    deterministically subsampled per bucket.  If a bucket is sparse (fewer
    units than its target), all available units are taken and the shortfall
    is redistributed proportionally to the remaining buckets.

    Returns a dict mapping each bucket name to a flat list of scenarios.
    """

    learnable_units = list(units_by_bucket.get(LEARNABLE, []))
    easy_units = list(units_by_bucket.get(EASY, []))
    curriculum_units = list(units_by_bucket.get(TOO_HARD, []))

    if target_size is None:
        return {
            LEARNABLE: _flatten_units(learnable_units),
            EASY: _flatten_units(easy_units),
            CURRICULUM_BRIDGE: _flatten_units(curriculum_units),
        }

    if target_size < 1:
        raise ValueError("target_size must be >= 1")

    rng = random.Random(seed)
    f_l, f_e, f_c = fractions
    total_fraction = f_l + f_e + f_c
    if total_fraction <= 0:
        raise ValueError(f"fractions must sum to > 0, got {fractions}")
    f_l, f_e, f_c = f_l / total_fraction, f_e / total_fraction, f_c / total_fraction

    # Initial targets (in scenario count).
    target_l = round(target_size * f_l)
    target_e = round(target_size * f_e)
    target_c = target_size - target_l - target_e  # absorb remainder

    # Count available scenarios per bucket.
    avail_l = sum(len(u) for u in learnable_units)
    avail_e = sum(len(u) for u in easy_units)
    avail_c = sum(len(u) for u in curriculum_units)

    # Clamp to available and collect shortfall for redistribution.
    actual_l = min(target_l, avail_l)
    actual_e = min(target_e, avail_e)
    actual_c = min(target_c, avail_c)
    shortfall = (target_l - actual_l) + (target_e - actual_e) + (target_c - actual_c)

    # Redistribute shortfall to buckets that have surplus, proportionally.
    if shortfall > 0:
        surplus_l = avail_l - actual_l
        surplus_e = avail_e - actual_e
        surplus_c = avail_c - actual_c
        total_surplus = surplus_l + surplus_e + surplus_c
        if total_surplus > 0:
            extra_l = min(surplus_l, round(shortfall * surplus_l / total_surplus))
            extra_e = min(surplus_e, round(shortfall * surplus_e / total_surplus))
            extra_c = min(surplus_c, shortfall - extra_l - extra_e)
            actual_l += extra_l
            actual_e += extra_e
            actual_c += extra_c

    selected_l = _sample_units_to_fill(learnable_units, actual_l, rng)
    selected_e = _sample_units_to_fill(easy_units, actual_e, rng)
    selected_c = _sample_units_to_fill(curriculum_units, actual_c, rng)

    return {
        LEARNABLE: selected_l,
        EASY: selected_e,
        CURRICULUM_BRIDGE: selected_c,
    }


def filter_covered_scenarios(
    scenarios: Sequence[RLTaskScenario],
    sidecar: LearnabilitySidecar,
) -> tuple[list[RLTaskScenario], list[str]]:
    """Filter scenarios to fully covered sampling units.

    Returns ``(covered, excluded_task_ids)``.  This is the explicit
    covered-unit filtering path for T2 sampled sidecars where only a subset
    of tasks were probed.  A contrast pair is admitted only when every member
    has a sidecar row.  Incomplete units are excluded whole, so covered-only
    operation cannot split a pair or admit an unprobed sibling.
    """

    covered: list[RLTaskScenario] = []
    excluded: list[str] = []
    for unit in sampling_units_for_phase6(scenarios):
        if all(sidecar.get(scenario.task_id) is not None for scenario in unit):
            covered.extend(unit)
        else:
            excluded.extend(scenario.task_id for scenario in unit)
    return covered, excluded


def build_learnability_pool(
    scenarios: Sequence[RLTaskScenario],
    sidecar: LearnabilitySidecar,
    config: LearnabilityPoolConfig,
    *,
    target_size: int | None = None,
) -> LearnabilityPool:
    """Build a composed learnability pool from scenarios and a sidecar.

    This is the primary entry point used by the training loop.  It buckets
    sampling units, composes the 80/10/10 split, and returns a
    :class:`LearnabilityPool` with observed composition and metadata.

    Coverage behaviour (never silently mixes unprobed tasks):

    * ``require_full_coverage=True``: every scenario task_id must be in the
      sidecar.  Missing tasks raise :class:`SidecarError`, which triggers
      whole-pool legacy fallback in the caller when ``allow_legacy_fallback``
      is set.
    * ``require_full_coverage=False``: sampling units with any missing sidecar
      row are explicitly filtered out before bucketing.  Only fully probed
      units enter the pool, preserving contrast-pair atomicity.  Excluded task
      IDs are counted in the startup audit log.
    """

    if config.require_full_coverage:
        # Strict: any missing task_id raises, triggering whole-pool fallback.
        units_by_bucket, bucket_by_unit_key = bucket_sampling_units(
            scenarios, sidecar, require_coverage=True
        )
    else:
        # Explicit filtering: only probed tasks enter the pool.
        covered, excluded = filter_covered_scenarios(scenarios, sidecar)
        if excluded:
            print(
                f"[phase6] learnability pool: {len(excluded)} task(s) in incomplete "
                "sidecar sampling unit(s) explicitly excluded from pool "
                "(require_full_coverage=False)",
                flush=True,
            )
        if not covered:
            raise SidecarError("no scenarios have sidecar coverage; cannot build learnability pool")
        units_by_bucket, bucket_by_unit_key = bucket_sampling_units(
            covered, sidecar, require_coverage=True
        )

    composed = compose_learnability_pool(
        units_by_bucket,
        target_size=target_size,
        fractions=(
            config.learnable_fraction,
            config.easy_canary_fraction,
            config.curriculum_bridge_fraction,
        ),
        seed=config.seed,
    )

    learnable = composed[LEARNABLE]
    easy_canary = composed[EASY]
    curriculum_bridge = composed[CURRICULUM_BRIDGE]
    total = len(learnable) + len(easy_canary) + len(curriculum_bridge)
    observed_counts = {
        LEARNABLE: len(learnable),
        EASY: len(easy_canary),
        CURRICULUM_BRIDGE: len(curriculum_bridge),
    }
    observed_fractions: dict[str, float] = {
        bucket: (count / total if total else 0.0) for bucket, count in observed_counts.items()
    }

    return LearnabilityPool(
        learnable=learnable,
        easy_canary=easy_canary,
        curriculum_bridge=curriculum_bridge,
        bucket_by_unit_key=bucket_by_unit_key,
        sidecar=sidecar,
        config=config,
        observed_counts=observed_counts,
        observed_fractions=observed_fractions,
        pool_version=sidecar.pool_version,
    )


def learnability_pool_metadata(pool: LearnabilityPool) -> dict[str, Any]:
    """Return a metadata dict suitable for startup logs and run-report output.

    Includes pool version, sidecar path/hash, probe checkpoint, probe date,
    pass criterion, and observed composition.
    """

    sidecar = pool.sidecar
    return {
        "pool_version": pool.pool_version,
        "learnability_pool_enabled": True,
        "sidecar_path": str(sidecar.path) if sidecar else None,
        "sidecar_hash": sidecar.file_hash if sidecar else None,
        "probe_checkpoint": sidecar.probe_checkpoint if sidecar else None,
        "probe_date": sidecar.probe_date if sidecar else None,
        "pass_criterion": sidecar.pass_criterion if sidecar else None,
        "sampling_params": dict(sidecar.sampling_params)
        if sidecar and sidecar.sampling_params
        else None,
        "target_fractions": {
            "learnable": pool.config.learnable_fraction,
            "easy_canary": pool.config.easy_canary_fraction,
            "curriculum_bridge": pool.config.curriculum_bridge_fraction,
        },
        "observed_counts": dict(pool.observed_counts),
        "observed_fractions": dict(pool.observed_fractions),
        "total_scenarios": len(pool.all_scenarios),
        "n_sidecar_tasks": len(sidecar.rows) if sidecar else 0,
    }


def learnability_pool_metrics(pool: LearnabilityPool) -> dict[str, float]:
    """Return numeric pool metadata suitable for W&B / history logging."""

    return {
        "pool/learnable_count": float(pool.observed_counts.get(LEARNABLE, 0)),
        "pool/easy_canary_count": float(pool.observed_counts.get(EASY, 0)),
        "pool/curriculum_bridge_count": float(pool.observed_counts.get(CURRICULUM_BRIDGE, 0)),
        "pool/learnable_fraction": float(pool.observed_fractions.get(LEARNABLE, 0.0)),
        "pool/easy_canary_fraction": float(pool.observed_fractions.get(EASY, 0.0)),
        "pool/curriculum_bridge_fraction": float(
            pool.observed_fractions.get(CURRICULUM_BRIDGE, 0.0)
        ),
        "pool/total_scenarios": float(len(pool.all_scenarios)),
    }


def selected_learnability_metrics(
    batch: Sequence[RLTaskScenario],
    bucket_by_unit_key: dict[str, str],
) -> dict[str, float]:
    """Return sampler selected-group counts by learnability bucket.

    Alongside the existing terminal-bucket metrics, this reports how many
    selected scenarios fall into each learnability bucket.
    """

    counts: dict[str, int] = {}
    for scenario in batch:
        key = sampling_unit_key(scenario)
        bucket = bucket_by_unit_key.get(key, "unknown")
        counts[bucket] = counts.get(bucket, 0) + 1
    metrics: dict[str, float] = {}
    for bucket, count in sorted(counts.items()):
        metrics[f"sampler/learnability/{bucket}/selected_groups"] = float(count)
    return metrics


def validate_fractions(
    learnable: float,
    easy_canary: float,
    curriculum_bridge: float,
) -> tuple[float, float, float]:
    """Validate and normalise the 80/10/10 fractions."""

    fractions = (learnable, easy_canary, curriculum_bridge)
    for label, value in zip(
        ("learnable", "easy_canary", "curriculum_bridge"), fractions, strict=True
    ):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(f"{label}_fraction must be numeric, got {type(value).__name__}")
        if value < 0 or value > 1:
            raise ValueError(f"{label}_fraction must be in [0, 1], got {value}")
    total = sum(fractions)
    if total <= 0:
        raise ValueError(f"fractions must sum to > 0, got {fractions}")
    if total != 1.0:
        # Normalise to sum 1.0 but warn via the returned tuple.
        return (learnable / total, easy_canary / total, curriculum_bridge / total)
    return fractions


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _flatten_units(units: list[list[RLTaskScenario]]) -> list[RLTaskScenario]:
    return [scenario for unit in units for scenario in unit]


def _sample_units_to_fill(
    units: list[list[RLTaskScenario]],
    target_scenario_count: int,
    rng: random.Random,
) -> list[RLTaskScenario]:
    """Deterministically sample whole units until ``target_scenario_count``
    scenarios are filled.  Units are never split and never duplicated.
    """

    if target_scenario_count <= 0 or not units:
        return []

    shuffled = list(units)
    rng.shuffle(shuffled)

    selected: list[list[RLTaskScenario]] = []
    selected_keys: set[str] = set()
    count = 0
    for unit in shuffled:
        key = sampling_unit_key(unit[0])
        if key in selected_keys:
            continue
        if count + len(unit) > target_scenario_count:
            # Try to find a smaller unit that fits.
            remaining = target_scenario_count - count
            small = [
                u
                for u in shuffled
                if len(u) <= remaining and sampling_unit_key(u[0]) not in selected_keys
            ]
            if small:
                pick = min(small, key=len)
                selected.append(pick)
                selected_keys.add(sampling_unit_key(pick[0]))
                count += len(pick)
                if count >= target_scenario_count:
                    break
            continue
        selected.append(unit)
        selected_keys.add(key)
        count += len(unit)
        if count >= target_scenario_count:
            break

    return _flatten_units(selected)


__all__ = [
    "CURRICULUM_BRIDGE",
    "DEFAULT_CURRICULUM_BRIDGE_FRACTION",
    "DEFAULT_EASY_CANARY_FRACTION",
    "DEFAULT_FRACTIONS",
    "DEFAULT_LEARNABLE_FRACTION",
    "EASY",
    "LEARNABLE",
    "POOL_VERSION_PREFIX",
    "TOO_HARD",
    "VALID_LEARNABILITY_BUCKETS",
    "LearnabilityPool",
    "LearnabilityPoolConfig",
    "LearnabilitySidecar",
    "SidecarError",
    "SidecarRow",
    "bucket_sampling_units",
    "build_learnability_pool",
    "compose_learnability_pool",
    "filter_covered_scenarios",
    "learnability_pool_metadata",
    "learnability_pool_metrics",
    "load_learnability_sidecar",
    "parse_sidecar_row",
    "selected_learnability_metrics",
    "sidecar_file_hash",
    "unit_learnability_bucket",
    "validate_fractions",
]
