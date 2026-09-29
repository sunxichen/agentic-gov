"""Phase 6 GRPO training loop on OpenPipe ART.

The functions in this file are server-facing.  They still keep imports lazy so
``ruff``/unit tests can run on the local Mac environment without ART installed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import traceback
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, cast

from phase6.art.learnability_pool import EASY as V1_EASY
from phase6.art.learnability_pool import (
    LearnabilityPool,
    LearnabilityPoolConfig,
    SidecarError,
    build_learnability_pool,
    learnability_pool_metadata,
    learnability_pool_metrics,
    load_learnability_sidecar,
    selected_learnability_metrics,
)
from phase6.art.learnability_pool_v2 import (
    EASY_CANARY,
    V2Route,
    build_f2_sampler_config_fields,
    build_v2_learnability_pool,
    compute_stratified_weights,
    derive_f2_gradient_surface,
    is_gradient_eligible,
    load_manifest_task_scenarios,
    load_v2_route,
    selected_v2_audit_rows,
    selected_v2_probe_pass_rate_mean,
)
from phase6.art.model_config import (
    Phase6BackendConfig,
    Phase6ModelConfig,
    close_backend,
    register_model_with_backend,
)
from phase6.art.monitoring import (
    flatten_groups,
    leak_monitor_pairs_from_trajectories,
    log_training_monitoring,
    monitor_simulator_leaks_for_rollouts,
    summarize_art_trajectories,
)
from phase6.art.rl_task_pool import (
    RLTaskScenario,
    assert_val_covers_phase6_buckets,
    load_rl_task_pool,
    sampling_unit_key,
)
from phase6.art.rollout import RewardClients, RolloutConfig, rollout
from phase6.art.scenario_sampler import (
    BucketKey,
    ScenarioSamplerConfig,
    natural_cyclic_select,
    sampler_config_metrics,
    select_train_step_scenarios,
    selected_bucket_metrics,
)
from phase6.art.stage_timing import StageBreakdown
from phase6.art.tier0_stability import (
    FuseDecision,
    GradGuardConfig,
    LRScheduleConfig,
    TrainFuseConfig,
    TrainFuseState,
    compute_learning_rate,
    grad_guard_telemetry,
    record_fuse_trigger,
    record_probe_result,
)
from phase6.s4r2_sr5_readiness import SR5RuntimeConfig, assert_sr5_runtime_guard

RolloutFactory = Callable[[Any, RLTaskScenario], Any]


@dataclass(frozen=True, slots=True)
class GRPOTrainConfig:
    dataset_root: Path = Path("phase3/datasets/stream1_v1.0")
    stream1_task_dir: Path | None = None
    split: str = "train"
    val_split: str = "val"
    train_steps: int = 2
    groups_per_step: int = 8
    group_size_k: int = 4
    learning_rate: float = 1e-5
    lr_schedule: str = "constant"
    lr_start: float | None = None
    lr_end: float | None = None
    seed: int = 20260609
    max_train_tasks: int | None = None
    max_val_tasks: int | None = None
    val_interval_steps: int = 1
    val_groups_per_step: int = 4
    task_type_filter: set[str] | None = None
    dynamic_filter_epsilon: float = 1e-12
    loan_escalate_min_fraction: float = 0.0
    leak_warn_threshold: float = 0.05
    checkpoint_cleanup_interval_steps: int = 1
    checkpoint_cleanup_metric: str = "val/strict_success"
    kl_penalty_coef: float = 0.04
    variance_aware_sampling: bool = False
    variance_aware_target_fraction: float = 0.0
    variance_aware_baseline_mode: str = "natural"
    variance_aware_bucket_weights: dict[BucketKey, float] | None = None
    variance_aware_baseline_excluded_buckets: frozenset[BucketKey] = frozenset()
    variance_aware_boundary_canary_interval_steps: int = 0
    variance_aware_boundary_canary_buckets: tuple[BucketKey, ...] = ()
    train_fuse: TrainFuseConfig = field(default_factory=TrainFuseConfig)
    grad_guard: GradGuardConfig = field(default_factory=GradGuardConfig)
    # Phase 6 Tier 1 T3 — learnability pool
    learnability_pool_enabled: bool = False
    learnability_sidecar_path: Path | None = None
    learnability_learnable_fraction: float = 0.8
    learnability_easy_canary_fraction: float = 0.1
    learnability_curriculum_bridge_fraction: float = 0.1
    learnability_require_full_coverage: bool = True
    learnability_allow_legacy_fallback: bool = False
    # Phase 6 S3-R R2 -> T4-R — learnability-v2 route + selection audit
    learnability_v2_route_path: Path | None = None
    learnability_selection_audit_path: Path | None = None
    learnability_outcome_audit_path: Path | None = None
    learnability_v2_t7_task_path: Path = Path("phase6/data/hard_instances_v1/hard_tasks_v1.jsonl")
    learnability_v2_t7_manifest_path: Path = Path(
        "phase6/runs/s3_control/cuda-t7-hard-probe/evidence/classification/training_manifest.jsonl"
    )
    # Phase 6 S3-R2 F2 — gradient surface de-sat (default off; T4-R2 enables)
    f2_desat_surface_enabled: bool = False
    # Amendment A4 — matched pre-filter non-canary residual telemetry.
    a4_residual_accounting_enabled: bool = False
    # A7 Dev-only diagnostic: any requested SR5 activation fails before ART.
    # It deliberately does not implement curriculum progression or authorization.
    sr5_runtime: SR5RuntimeConfig = field(default_factory=SR5RuntimeConfig)
    # Authorized SR6 C0 Range-80 exact-manifest path (no resample / no ART pool).
    exact_candidate_manifest_path: Path | None = None
    exact_manifest_stream1_task_dir: Path | None = None
    exact_exposure_ledger_path: Path | None = None
    # ``smoke`` (10-step) or ``formal_c0_c15`` (15-step natural cyclic + audit schedule).
    exact_manifest_mode: str = "smoke"
    exact_formal_schedule_path: Path | None = None


def reward_variance(rewards: Sequence[float]) -> float:
    """Population variance used for GRPO dynamic filtering."""

    if not rewards:
        return 0.0
    mean = sum(rewards) / len(rewards)
    return sum((reward - mean) ** 2 for reward in rewards) / len(rewards)


def should_keep_group(rewards: Sequence[float], *, epsilon: float = 1e-12) -> bool:
    """Return False when a group has no reward variance/no GRPO signal."""

    if len(rewards) < 2:
        return False
    return reward_variance(rewards) > epsilon


def filter_zero_variance_groups(groups: Sequence[Any], *, epsilon: float = 1e-12) -> list[Any]:
    """Drop ART TrajectoryGroups whose rewards are all equal."""

    kept: list[Any] = []
    for group in groups:
        trajectories = list(getattr(group, "trajectories", []) or [])
        rewards = [float(getattr(traj, "reward", 0.0)) for traj in trajectories]
        if should_keep_group(rewards, epsilon=epsilon):
            kept.append(group)
    return kept


def select_step_scenarios(
    scenarios: Sequence[RLTaskScenario],
    *,
    step: int,
    groups_per_step: int,
) -> list[RLTaskScenario]:
    """Deterministically cycle through scenarios while preserving sibling keys."""

    return natural_cyclic_select(scenarios, step=step, groups_per_step=groups_per_step)


def _maybe_append_exact_exposure_ledger(
    train_config: GRPOTrainConfig,
    *,
    step: int,
    batch: Sequence[RLTaskScenario],
    groups: Sequence[Any],
    metrics: dict[str, Any],
) -> None:
    """Persist SR6 exact-manifest step exposure when ledger path is configured."""

    ledger_path = train_config.exact_exposure_ledger_path
    if ledger_path is None:
        return
    from phase6.sr6_c0_range80_manifest_loader import append_step_exposure_ledger

    variances: list[float] = []
    for group in groups:
        trajectories = list(getattr(group, "trajectories", []) or [])
        rewards = [float(getattr(traj, "reward", 0.0)) for traj in trajectories]
        variances.append(float(reward_variance(rewards)))
    append_step_exposure_ledger(
        ledger_path,
        step=step,
        batch=batch,
        group_size_k=train_config.group_size_k,
        metrics=metrics,
        within_group_variances=variances,
    )


def configure_agent_request_limiter(config: RolloutConfig) -> RolloutConfig:
    """Optionally limit concurrent ART inference requests for runtime debugging."""

    limit = int(os.getenv("AGENT_MAX_CONCURRENT_REQUESTS", "0"))
    if limit > 0 and config.agent_request_limiter is None:
        config.agent_request_limiter = asyncio.Semaphore(limit)
    return config


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _rollout_weights_mode(config: Phase6ModelConfig | None = None) -> str | None:
    mode = None if config is None else config.rollout_weights_mode
    if mode is None:
        mode = os.getenv("ART_ROLLOUT_WEIGHTS_MODE")
    if mode is None or mode.strip() == "":
        return None
    return mode.strip().lower()


def should_skip_art_close_on_success(config: Phase6ModelConfig | None = None) -> bool:
    """Avoid ART's merged NCCL close hang after successful training.

    LoRA serving exits cleanly through ART's normal close path.  Merged rollout
    serving can hang in ART's NCCL weight-transfer ``destroy_comm`` after all
    training work and weight updates have already completed.  Default this
    post-success close bypass only for merged mode; callers can force either
    behaviour with ``PHASE6_SKIP_ART_CLOSE_ON_SUCCESS``.
    """

    explicit = os.getenv("PHASE6_SKIP_ART_CLOSE_ON_SUCCESS")
    if explicit is not None:
        return _env_bool("PHASE6_SKIP_ART_CLOSE_ON_SUCCESS", False)
    return _rollout_weights_mode(config) == "merged"


def should_skip_art_close_on_failure(config: Phase6ModelConfig | None = None) -> bool:
    """Avoid the same merged NCCL close hang on the failure cleanup path.

    When a gather/train exception fires, ``train_grpo`` still enters ``finally``
    and would otherwise call ``close_backend`` before the original traceback can
    reach ``async_main``.  Merged mode defaults to skipping that close so the
    real exception is printed; override with ``PHASE6_SKIP_ART_CLOSE_ON_FAILURE``.
    """

    explicit = os.getenv("PHASE6_SKIP_ART_CLOSE_ON_FAILURE")
    if explicit is not None:
        return _env_bool("PHASE6_SKIP_ART_CLOSE_ON_FAILURE", False)
    return _rollout_weights_mode(config) == "merged"


def _log_gather_group_exceptions(groups: Sequence[Any], *, label: str) -> None:
    """Print any ART group-level exceptions that were swallowed under max_exceptions."""

    total = 0
    for group_index, group in enumerate(groups):
        exceptions = getattr(group, "exceptions", None) or []
        for exc_index, exc in enumerate(exceptions):
            total += 1
            exc_type = getattr(exc, "type", type(exc).__name__)
            exc_message = getattr(exc, "message", str(exc))
            exc_tb = getattr(exc, "traceback", None)
            print(
                f"[phase6] {label} group[{group_index}] exception[{exc_index}]: "
                f"type={exc_type} message={exc_message}",
                flush=True,
            )
            if exc_tb:
                print(exc_tb, flush=True)
    if total:
        print(f"[phase6] {label}: logged {total} group-level exception(s)", flush=True)


async def collect_train_groups(
    *,
    model: Any,
    scenarios: Sequence[RLTaskScenario],
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig,
    group_size_k: int,
    stage_breakdown: StageBreakdown | None = None,
    step: int | None = None,
    split: str = "train",
) -> list[Any]:
    """Collect ART trajectory groups for selected scenarios using the legacy per-rollout gather path."""

    try:
        import art  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - server-only dependency
        raise RuntimeError("collect_train_groups requires openpipe-art") from exc

    # Each ART TrajectoryGroup below is K rollouts of one scenario, so canonical
    # A/B and naturalized siblings are already isolated across groups.  Do not
    # add pair-aware co-scheduling unless contrast-set eval shows boundary collapse.
    rollout_config = configure_agent_request_limiter(rollout_config)
    if stage_breakdown is not None:
        # Per-call copy so concurrent train/val collections never share an
        # accumulator; the agent-request semaphore is shared by reference.
        rollout_config = replace(rollout_config, stage_breakdown=stage_breakdown)

    n_scenarios = len(scenarios)
    n_rollouts = n_scenarios * group_size_k
    step_label = f"step={step} " if step is not None else ""
    task_ids = [
        getattr(getattr(s, "task", s), "task_id", getattr(s, "task_id", "?")) for s in scenarios
    ]
    print(
        f"[phase6] gather start {step_label}split={split} "
        f"groups={n_scenarios} group_size_k={group_size_k} rollouts={n_rollouts} "
        f"task_ids={task_ids}",
        flush=True,
    )

    max_exceptions = float(os.getenv("PHASE6_GATHER_MAX_EXCEPTIONS", "0"))
    try:
        groups = await art.gather_trajectory_groups(
            (
                art.TrajectoryGroup(
                    rollout(
                        model,
                        scenario,
                        simulator=simulator,
                        reward_clients=reward_clients,
                        config=rollout_config,
                    )
                    for _ in range(group_size_k)
                )
                for scenario in scenarios
            ),
            max_exceptions=max_exceptions,
        )
    except BaseException as exc:
        # ART's gather re-raises the first rollout exception when
        # max_exceptions=0, but does not print type/message.  Log eagerly so a
        # subsequent NCCL close hang cannot hide the root cause.
        print(
            f"[phase6] gather FAILED {step_label}split={split} "
            f"type={type(exc).__name__} message={exc!s}",
            flush=True,
        )
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise

    groups_list = cast(list[Any], groups)
    _log_gather_group_exceptions(
        groups_list,
        label=f"gather {step_label}split={split}".strip(),
    )
    print(
        f"[phase6] gather done {step_label}split={split} groups={len(groups_list)}",
        flush=True,
    )
    return groups_list


async def train_grpo(
    *,
    model_config: Phase6ModelConfig,
    backend_config: Phase6BackendConfig,
    train_config: GRPOTrainConfig,
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig | None = None,
) -> dict[str, Any]:
    """Run the Phase 6 ART GRPO loop on the CUDA server."""

    # This check happens before any ART/model/backend registration. The default
    # disabled config preserves the existing scalar-K path; SR5 activation fails closed.
    assert_sr5_runtime_guard(
        train_config.sr5_runtime, actual_gradient_group_k=train_config.group_size_k
    )
    if (
        train_config.learnability_pool_enabled
        and train_config.learnability_v2_route_path is not None
        and train_config.train_steps > 0
        and train_config.learnability_selection_audit_path is None
    ):
        raise SidecarError(
            "learnability-v2 training requires learnability_selection_audit_path "
            "to preserve the T4-R selection evidence"
        )
    if train_config.a4_residual_accounting_enabled:
        if not train_config.f2_desat_surface_enabled:
            raise SidecarError("A4 residual accounting requires the F2 gradient surface")
        if train_config.learnability_v2_route_path is None:
            raise SidecarError("A4 residual accounting requires learnability-v2 route metadata")
        if train_config.learnability_outcome_audit_path is None:
            raise SidecarError(
                "A4 residual accounting requires learnability_outcome_audit_path "
                "for pre-filter per-group outcomes"
            )

    rollout_cfg = rollout_config or RolloutConfig()
    model, backend = await register_model_with_backend(model_config, backend_config)
    completed = False
    try:
        learnability_pool: LearnabilityPool | None = None
        v2_route: V2Route | None = None
        exact_manifest_path = train_config.exact_candidate_manifest_path
        if exact_manifest_path is not None:
            if (
                train_config.learnability_pool_enabled
                or train_config.variance_aware_sampling
                or train_config.f2_desat_surface_enabled
                or train_config.a4_residual_accounting_enabled
                or train_config.learnability_v2_route_path is not None
            ):
                raise ValueError(
                    "exact_candidate_manifest_path forbids learnability/variance-aware/"
                    "F2/A4/ART prototype sampling surfaces"
                )
            mode = train_config.exact_manifest_mode or "smoke"
            # SR6 Range-80 skeleton needs stream1 task-dir join; T4 Phase D/E1
            # embed full CanonicalTask payloads in the manifest (no stream1).
            if (
                train_config.exact_manifest_stream1_task_dir is None
                and mode
                not in {
                    "t4_phase_d",
                    "t4_phase_e1",
                    "t4_phase_e2",
                    "t4_phase_e3",
                    "t4_phase_e4",
                    "t4_phase_e5",
                }
            ):
                raise ValueError(
                    "exact_candidate_manifest_path requires exact_manifest_stream1_task_dir"
                )
            if mode == "formal_c0_c15":
                if train_config.train_steps != 15 or train_config.groups_per_step != 8:
                    raise ValueError(
                        "formal_c0_c15 exact manifest requires train_steps=15 and groups_per_step=8"
                    )
                if train_config.group_size_k != 8:
                    raise ValueError("formal_c0_c15 exact manifest requires group_size_k=8")
            if mode == "t4_phase_d":
                # P5-T4 Phase D: the frozen T4 schedule prefix (10 steps x 8
                # groups) drives the groups — never the generic sampler.  The
                # phase_d adapter embeds canonical task payloads, so no
                # stream1 task-dir join is needed.
                from phase6.plan030_p5_t4_phase_d import (
                    PHASE_D_GROUP_SIZE_K,
                    PHASE_D_GROUPS_PER_STEP,
                    PHASE_D_STEPS,
                    load_t4_phase_d_scenarios,
                )

                if (
                    train_config.train_steps != PHASE_D_STEPS
                    or train_config.groups_per_step != PHASE_D_GROUPS_PER_STEP
                ):
                    raise ValueError(
                        "t4_phase_d exact manifest requires "
                        f"train_steps={PHASE_D_STEPS} and groups_per_step={PHASE_D_GROUPS_PER_STEP}"
                    )
                if train_config.group_size_k != PHASE_D_GROUP_SIZE_K:
                    raise ValueError(
                        f"t4_phase_d exact manifest requires group_size_k={PHASE_D_GROUP_SIZE_K}"
                    )
                loaded = load_t4_phase_d_scenarios(manifest_path=exact_manifest_path)
            elif mode == "t4_phase_e1":
                # P5-T4 Phase E1: frozen T4 schedule steps 1–100 x 8 groups.
                from phase6.plan030_p5_t4_phase_e1 import (
                    PHASE_E1_GROUP_SIZE_K,
                    PHASE_E1_GROUPS_PER_STEP,
                    PHASE_E1_STEPS,
                    load_t4_phase_e1_scenarios,
                )

                if (
                    train_config.train_steps != PHASE_E1_STEPS
                    or train_config.groups_per_step != PHASE_E1_GROUPS_PER_STEP
                ):
                    raise ValueError(
                        "t4_phase_e1 exact manifest requires "
                        f"train_steps={PHASE_E1_STEPS} and groups_per_step={PHASE_E1_GROUPS_PER_STEP}"
                    )
                if train_config.group_size_k != PHASE_E1_GROUP_SIZE_K:
                    raise ValueError(
                        f"t4_phase_e1 exact manifest requires group_size_k={PHASE_E1_GROUP_SIZE_K}"
                    )
                loaded = load_t4_phase_e1_scenarios(manifest_path=exact_manifest_path)
            elif mode == "t4_phase_e2":
                from phase6.plan030_p5_t4_phase_e2 import (
                    PHASE_E2_ART_TRAIN_STEPS,
                    PHASE_E2_GROUP_SIZE_K,
                    PHASE_E2_GROUPS_PER_STEP,
                    load_t4_phase_e2_scenarios,
                )

                if (
                    train_config.train_steps != PHASE_E2_ART_TRAIN_STEPS
                    or train_config.groups_per_step != PHASE_E2_GROUPS_PER_STEP
                ):
                    raise ValueError(
                        "t4_phase_e2 exact manifest requires "
                        f"train_steps={PHASE_E2_ART_TRAIN_STEPS} and "
                        f"groups_per_step={PHASE_E2_GROUPS_PER_STEP}"
                    )
                if train_config.group_size_k != PHASE_E2_GROUP_SIZE_K:
                    raise ValueError(
                        f"t4_phase_e2 exact manifest requires group_size_k={PHASE_E2_GROUP_SIZE_K}"
                    )
                loaded = load_t4_phase_e2_scenarios(manifest_path=exact_manifest_path)
            elif mode == "t4_phase_e3":
                from phase6.plan030_p5_t4_phase_e3 import (
                    PHASE_E3_ART_TRAIN_STEPS,
                    PHASE_E3_GROUP_SIZE_K,
                    PHASE_E3_GROUPS_PER_STEP,
                    load_t4_phase_e3_scenarios,
                )

                if (
                    train_config.train_steps != PHASE_E3_ART_TRAIN_STEPS
                    or train_config.groups_per_step != PHASE_E3_GROUPS_PER_STEP
                ):
                    raise ValueError(
                        "t4_phase_e3 exact manifest requires "
                        f"train_steps={PHASE_E3_ART_TRAIN_STEPS} and "
                        f"groups_per_step={PHASE_E3_GROUPS_PER_STEP}"
                    )
                if train_config.group_size_k != PHASE_E3_GROUP_SIZE_K:
                    raise ValueError(
                        f"t4_phase_e3 exact manifest requires group_size_k={PHASE_E3_GROUP_SIZE_K}"
                    )
                loaded = load_t4_phase_e3_scenarios(manifest_path=exact_manifest_path)
            elif mode == "t4_phase_e4":
                from phase6.plan030_p5_t4_phase_e4 import (
                    PHASE_E4_ART_TRAIN_STEPS,
                    PHASE_E4_GROUP_SIZE_K,
                    PHASE_E4_GROUPS_PER_STEP,
                    load_t4_phase_e4_scenarios,
                )

                if (
                    train_config.train_steps != PHASE_E4_ART_TRAIN_STEPS
                    or train_config.groups_per_step != PHASE_E4_GROUPS_PER_STEP
                ):
                    raise ValueError(
                        "t4_phase_e4 exact manifest requires "
                        f"train_steps={PHASE_E4_ART_TRAIN_STEPS} and "
                        f"groups_per_step={PHASE_E4_GROUPS_PER_STEP}"
                    )
                if train_config.group_size_k != PHASE_E4_GROUP_SIZE_K:
                    raise ValueError(
                        f"t4_phase_e4 exact manifest requires group_size_k={PHASE_E4_GROUP_SIZE_K}"
                    )
                loaded = load_t4_phase_e4_scenarios(manifest_path=exact_manifest_path)
            elif mode == "t4_phase_e5":
                from phase6.plan030_p5_t4_phase_e5 import (
                    PHASE_E5_ART_TRAIN_STEPS,
                    PHASE_E5_GROUP_SIZE_K,
                    PHASE_E5_GROUPS_PER_STEP,
                    load_t4_phase_e5_scenarios,
                )

                if (
                    train_config.train_steps != PHASE_E5_ART_TRAIN_STEPS
                    or train_config.groups_per_step != PHASE_E5_GROUPS_PER_STEP
                ):
                    raise ValueError(
                        "t4_phase_e5 exact manifest requires "
                        f"train_steps={PHASE_E5_ART_TRAIN_STEPS} and "
                        f"groups_per_step={PHASE_E5_GROUPS_PER_STEP}"
                    )
                if train_config.group_size_k != PHASE_E5_GROUP_SIZE_K:
                    raise ValueError(
                        f"t4_phase_e5 exact manifest requires group_size_k={PHASE_E5_GROUP_SIZE_K}"
                    )
                loaded = load_t4_phase_e5_scenarios(manifest_path=exact_manifest_path)
            else:
                from phase6.sr6_c0_range80_manifest_loader import load_range80_scenarios

                loaded = load_range80_scenarios(
                    manifest_path=exact_manifest_path,
                    stream1_task_dir=train_config.exact_manifest_stream1_task_dir,
                    mode=mode,
                    schedule_path=train_config.exact_formal_schedule_path,
                )
            scenarios = list(loaded.scenarios)
            print(
                f"[phase6] exact manifest loaded: mode={mode} n={len(scenarios)} "
                f"sha={loaded.manifest_sha256} binding={loaded.binding_id} "
                f"config_sha={loaded.config_sha256} train_steps={train_config.train_steps}",
                flush=True,
            )
        elif train_config.learnability_pool_enabled:
            if train_config.learnability_v2_route_path is not None:
                v2_route, pool_result = _load_v2_learnability_pool_or_fallback(train_config)
                if pool_result is not None:
                    learnability_pool = pool_result
                    scenarios = pool_result.all_scenarios
                    if v2_route is None:
                        raise SidecarError("v2 pool loaded without route metadata")
                    _log_v2_learnability_pool_startup(pool_result, v2_route)
                else:
                    # Explicit legacy fallback — no v2 route is active.
                    v2_route = None
                    # Legacy fallback path — explicit, not silent.
                    scenarios = load_rl_task_pool(
                        dataset_root=train_config.dataset_root,
                        split=train_config.split,
                        stream1_task_dir=train_config.stream1_task_dir,
                        task_type_filter=train_config.task_type_filter,
                        max_tasks=train_config.max_train_tasks,
                        seed=train_config.seed,
                        loan_escalate_min_fraction=train_config.loan_escalate_min_fraction,
                    )
            else:
                pool_result = _load_learnability_pool_or_fallback(train_config)
                if pool_result is not None:
                    learnability_pool = pool_result
                    scenarios = pool_result.all_scenarios
                    _log_learnability_pool_startup(pool_result)
                else:
                    # Legacy fallback path — explicit, not silent.
                    scenarios = load_rl_task_pool(
                        dataset_root=train_config.dataset_root,
                        split=train_config.split,
                        stream1_task_dir=train_config.stream1_task_dir,
                        task_type_filter=train_config.task_type_filter,
                        max_tasks=train_config.max_train_tasks,
                        seed=train_config.seed,
                        loan_escalate_min_fraction=train_config.loan_escalate_min_fraction,
                    )
        else:
            scenarios = load_rl_task_pool(
                dataset_root=train_config.dataset_root,
                split=train_config.split,
                stream1_task_dir=train_config.stream1_task_dir,
                task_type_filter=train_config.task_type_filter,
                max_tasks=train_config.max_train_tasks,
                seed=train_config.seed,
                loan_escalate_min_fraction=train_config.loan_escalate_min_fraction,
            )
        if not scenarios:
            raise ValueError("no RL training scenarios loaded")
        if exact_manifest_path is not None:
            val_scenarios: list[RLTaskScenario] = []
        else:
            val_scenarios = load_rl_task_pool(
                dataset_root=train_config.dataset_root,
                split=train_config.val_split,
                stream1_task_dir=train_config.stream1_task_dir,
                task_type_filter=train_config.task_type_filter,
                max_tasks=train_config.max_val_tasks,
                seed=train_config.seed + 1,
            )
        if (
            val_scenarios
            and train_config.task_type_filter is None
            and train_config.max_val_tasks is None
        ):
            assert_val_covers_phase6_buckets(val_scenarios)

        sampler_config = _scenario_sampler_config(
            train_config,
            learnability_pool=learnability_pool,
            v2_route=v2_route,
        )
        f2_surface = (
            derive_f2_gradient_surface(v2_route)
            if v2_route is not None and train_config.f2_desat_surface_enabled
            else None
        )
        lr_config = LRScheduleConfig(
            schedule=train_config.lr_schedule,
            base_lr=train_config.learning_rate,
            start_lr=train_config.lr_start,
            end_lr=train_config.lr_end,
        )
        fuse_state = TrainFuseState(train_config.train_fuse)
        start_step = await model.get_step()
        for step in range(start_step, train_config.train_steps):
            batch = select_train_step_scenarios(
                scenarios,
                step=step,
                groups_per_step=train_config.groups_per_step,
                config=sampler_config,
            )
            # T4-R / T4-R2 v2 selection audit: append one JSONL row per selected
            # task before the rollout, and fail closed if any task lacks v2
            # route metadata.  Also surfaces the mean probe pass-rate metric.
            if v2_route is not None:
                _append_v2_selection_audit(
                    batch,
                    v2_route,
                    step=step,
                    audit_path=train_config.learnability_selection_audit_path,
                    f2_surface=f2_surface,
                )
            stage_breakdown = (
                StageBreakdown() if _env_bool("PHASE6_STAGE_BREAKDOWN", True) else None
            )
            groups = await collect_train_groups(
                model=model,
                scenarios=batch,
                simulator=simulator,
                reward_clients=reward_clients,
                rollout_config=rollout_cfg,
                group_size_k=train_config.group_size_k,
                stage_breakdown=stage_breakdown,
                step=step,
                split="train",
            )
            if stage_breakdown is not None and stage_breakdown.total > 0:
                print(f"[step {step}] {stage_breakdown.summary_line()}", flush=True)
            monitoring_metrics = await _log_and_guard_monitoring(
                groups=groups,
                step=step,
                split="train",
                leak_warn_threshold=train_config.leak_warn_threshold,
                wandb_run=_model_wandb_run(model),
            )
            pre_fuse_decision = fuse_state.evaluate(monitoring_metrics, step=step, phase="pre")
            _print_fuse_warnings(pre_fuse_decision, step=step)
            _print_fuse_probe(pre_fuse_decision, step=step)
            if pre_fuse_decision.probe_requested:
                pre_fuse_decision = await _handle_fuse_probe(
                    fuse_decision=pre_fuse_decision,
                    fuse_state=fuse_state,
                    model=model,
                    step=step,
                    val_scenarios=val_scenarios,
                    simulator=simulator,
                    reward_clients=reward_clients,
                    rollout_config=rollout_cfg,
                    train_config=train_config,
                )
            if pre_fuse_decision.triggered:
                fuse_metrics = {
                    "training_step": float(step),
                    **_numeric_prefixed_telemetry("fuse/pre", pre_fuse_decision.telemetry),
                    **grad_guard_telemetry(train_config.grad_guard),
                }
                await model.log(groups, metrics=fuse_metrics, step=step, split="train")
                print(pre_fuse_decision.message(step=step), flush=True)
                record_fuse_trigger(
                    pre_fuse_decision,
                    step=step,
                    state_summary=fuse_state.status_summary(),
                )
                raise RuntimeError(pre_fuse_decision.message(step=step))
            # Amendment A3 + F2: canary groups stay in gather/audit but never
            # enter the gradient path; zero-variance filter applies only to
            # non-canary (gradient-eligible surface) groups.
            canary_flags = _batch_canary_flags(
                batch,
                v2_route=v2_route,
                sampler_config=sampler_config,
                f2_enabled=train_config.f2_desat_surface_enabled,
            )
            gradient_groups = [
                group
                for group, is_canary in zip(groups, canary_flags, strict=True)
                if not is_canary
            ]
            train_groups = filter_zero_variance_groups(
                gradient_groups,
                epsilon=train_config.dynamic_filter_epsilon,
            )
            if train_config.a4_residual_accounting_enabled:
                _append_a4_outcome_audit(
                    groups=groups,
                    train_groups=train_groups,
                    batch=batch,
                    route=cast(V2Route, v2_route),
                    canary_flags=canary_flags,
                    step=step,
                    audit_path=cast(Path, train_config.learnability_outcome_audit_path),
                )
            if not train_groups:
                dynamic_metrics = _train_step_metrics(
                    groups=groups,
                    train_groups=train_groups,
                    batch=batch,
                    sampler_config=sampler_config,
                    epsilon=train_config.dynamic_filter_epsilon,
                    learnability_pool=learnability_pool,
                    v2_route=v2_route,
                    canary_flags=canary_flags,
                    gradient_groups=gradient_groups,
                    a4_residual_accounting_enabled=train_config.a4_residual_accounting_enabled,
                )
                current_lr = _absolute_step_lr(
                    train_config,
                    lr_config=lr_config,
                    step=step,
                    default_lr=compute_learning_rate(
                        lr_config,
                        step=step,
                        train_steps=train_config.train_steps,
                    ),
                )
                dynamic_metrics["training_step"] = float(step)
                dynamic_metrics["dynamic_filter/skipped_all_groups"] = 1.0
                dynamic_metrics.update(_lr_telemetry(lr_config, current_lr))
                dynamic_metrics.update(
                    _numeric_prefixed_telemetry("fuse/pre", pre_fuse_decision.telemetry)
                )
                dynamic_metrics.update(grad_guard_telemetry(train_config.grad_guard))
                if stage_breakdown is not None and stage_breakdown.total > 0:
                    dynamic_metrics.update(stage_breakdown.metrics())
                await model.log(
                    groups,
                    metrics=dynamic_metrics,
                    step=step,
                    split="train",
                )
                _maybe_append_exact_exposure_ledger(
                    train_config,
                    step=step,
                    batch=batch,
                    groups=groups,
                    metrics=dynamic_metrics,
                )
                await _maybe_log_val_rollouts(
                    model=model,
                    step=step,
                    scenarios=val_scenarios,
                    simulator=simulator,
                    reward_clients=reward_clients,
                    rollout_config=rollout_cfg,
                    train_config=train_config,
                )
                await _maybe_cleanup_checkpoints(
                    model,
                    step=step,
                    train_config=train_config,
                    skip_cleanup=fuse_state.has_active_quality_breach(),
                )
                continue
            current_lr = _absolute_step_lr(
                train_config,
                lr_config=lr_config,
                step=step,
                default_lr=compute_learning_rate(
                    lr_config,
                    step=step,
                    train_steps=train_config.train_steps,
                ),
            )
            result = await backend.train(
                model,
                train_groups,
                learning_rate=current_lr,
                kl_penalty_coef=train_config.kl_penalty_coef,
            )
            metrics = dict(getattr(result, "metrics", {}) or {})
            metrics.update(
                _train_step_metrics(
                    groups=groups,
                    train_groups=train_groups,
                    batch=batch,
                    sampler_config=sampler_config,
                    epsilon=train_config.dynamic_filter_epsilon,
                    learnability_pool=learnability_pool,
                    v2_route=v2_route,
                    canary_flags=canary_flags,
                    gradient_groups=gradient_groups,
                    a4_residual_accounting_enabled=train_config.a4_residual_accounting_enabled,
                )
            )
            metrics["training_step"] = float(result.step)
            metrics.update(_lr_telemetry(lr_config, current_lr))
            metrics.update(_numeric_prefixed_telemetry("fuse/pre", pre_fuse_decision.telemetry))
            metrics.update(grad_guard_telemetry(train_config.grad_guard, metrics))
            post_fuse_decision = fuse_state.evaluate(
                {**monitoring_metrics, **metrics},
                step=result.step,
                phase="post",
            )
            metrics.update(_numeric_prefixed_telemetry("fuse/post", post_fuse_decision.telemetry))
            if stage_breakdown is not None and stage_breakdown.total > 0:
                metrics.update(stage_breakdown.metrics())
            await model.log(train_groups, metrics=metrics, step=result.step, split="train")
            _maybe_append_exact_exposure_ledger(
                train_config,
                step=int(result.step),
                batch=batch,
                groups=groups,
                metrics=metrics,
            )
            _print_fuse_warnings(post_fuse_decision, step=result.step)
            _print_fuse_probe(post_fuse_decision, step=result.step)
            if post_fuse_decision.probe_requested:
                post_fuse_decision = await _handle_fuse_probe(
                    fuse_decision=post_fuse_decision,
                    fuse_state=fuse_state,
                    model=model,
                    step=result.step,
                    val_scenarios=val_scenarios,
                    simulator=simulator,
                    reward_clients=reward_clients,
                    rollout_config=rollout_cfg,
                    train_config=train_config,
                )
                metrics.update(
                    _numeric_prefixed_telemetry("fuse/probe", post_fuse_decision.telemetry)
                )
                await model.log(train_groups, metrics=metrics, step=result.step, split="train")
            if post_fuse_decision.triggered:
                print(post_fuse_decision.message(step=result.step), flush=True)
                record_fuse_trigger(
                    post_fuse_decision,
                    step=result.step,
                    state_summary=fuse_state.status_summary(),
                )
                raise RuntimeError(post_fuse_decision.message(step=result.step))
            _print_grad_guard_skip_warn(post_fuse_decision, step=result.step)
            await _maybe_log_val_rollouts(
                model=model,
                step=result.step,
                scenarios=val_scenarios,
                simulator=simulator,
                reward_clients=reward_clients,
                rollout_config=rollout_cfg,
                train_config=train_config,
            )
            await _maybe_cleanup_checkpoints(
                model,
                step=result.step,
                train_config=train_config,
                skip_cleanup=fuse_state.has_active_quality_breach(),
            )
        completed = True
    finally:
        # Print the original failure before any backend cleanup.  Merged-mode
        # NCCL destroy_comm can hang and otherwise swallow this traceback.
        failure = sys.exc_info()[1]
        if failure is not None:
            print("=== train_grpo FAILED (before backend close) ===", flush=True)
            print(
                f"[phase6] train_grpo exception type={type(failure).__name__} message={failure!s}",
                flush=True,
            )
            traceback.print_exception(type(failure), failure, failure.__traceback__)
            sys.stdout.flush()
            sys.stderr.flush()

        skip_close = (completed and should_skip_art_close_on_success(model_config)) or (
            not completed and should_skip_art_close_on_failure(model_config)
        )
        if skip_close:
            reason = "successful" if completed else "failed"
            print(
                f"[phase6] skipping ART backend.close after {reason} merged-mode training "
                "to avoid NCCL destroy_comm hang; launcher will clean up subprocesses",
                flush=True,
            )
        else:
            await close_backend(backend)
    return _train_run_metadata(
        v2_route=v2_route,
        learnability_pool=learnability_pool,
        a4_residual_accounting_enabled=train_config.a4_residual_accounting_enabled,
        learnability_outcome_audit_path=train_config.learnability_outcome_audit_path,
    )


def _absolute_step_lr(
    train_config: GRPOTrainConfig,
    *,
    lr_config: LRScheduleConfig,
    step: int,
    default_lr: float,
) -> float:
    """Return the LR for a zero-indexed ART step.

    For the T4 exact-manifest surface the T4 contract pins cosine LR
    ``1e-5 -> 3e-6`` over **absolute schedule steps 1..500**; decaying across
    the local ``TRAIN_STEPS`` window (10 for Phase D) would wrongly reach
    ``3e-6`` by smoke end.  ``plan030_p5_t4_train_driver.lr_for_step`` indexes
    absolute steps, so a 10-step Phase D run stays almost flat (~9.9944e-6 at
    step 10).  All other surfaces keep the historical per-run cosine.
    """

    if train_config.exact_manifest_mode in {
        "t4_phase_d",
        "t4_phase_e1",
        "t4_phase_e2",
        "t4_phase_e3",
        "t4_phase_e4",
        "t4_phase_e5",
    }:
        from phase6.plan030_p5_t4_train_driver import lr_for_step

        return float(lr_for_step(step + 1))  # ART step is 0-indexed
    return float(default_lr)


def _lr_telemetry(config: LRScheduleConfig, current_lr: float) -> dict[str, float]:
    start_lr = float(config.start_lr if config.start_lr is not None else config.base_lr)
    end_lr = float(config.end_lr if config.end_lr is not None else config.base_lr)
    return {
        "lr/current": float(current_lr),
        "lr/base": float(config.base_lr),
        "lr/start": start_lr,
        "lr/end": end_lr,
        "lr/schedule_constant": 1.0 if config.schedule == "constant" else 0.0,
        "lr/schedule_linear_decay": 1.0 if config.schedule == "linear_decay" else 0.0,
        "lr/schedule_cosine_decay": 1.0 if config.schedule == "cosine_decay" else 0.0,
    }


def _print_fuse_warnings(decision: Any, *, step: int) -> None:
    warning_message = getattr(decision, "warning_message", None)
    if not callable(warning_message):
        return
    message = warning_message(step=step)
    if message:
        print(message, flush=True)


def _print_fuse_probe(decision: Any, *, step: int) -> None:
    probe_message = getattr(decision, "probe_message", None)
    if not callable(probe_message):
        return
    message = probe_message(step=step)
    if message:
        print(message, flush=True)


def _print_grad_guard_skip_warn(decision: FuseDecision, *, step: int) -> None:
    """Print a warning when grad guard skip count in the rolling window is high."""
    skip_warn = decision.telemetry.get("grad_guard/skip_warn")
    if isinstance(skip_warn, (int, float)) and skip_warn >= 1.0:
        window_count = decision.telemetry.get("grad_guard/skip_window_count", 0.0)
        window_size = decision.telemetry.get("grad_guard/skip_window_size", 0.0)
        threshold = decision.telemetry.get("grad_guard/skip_warn_threshold", 3.0)
        print(
            f"[phase6] grad guard skip WARN at step {step}: "
            f"{window_count} skips in {window_size}-step window "
            f"(threshold={threshold}); data/loss anomaly suspected, "
            f"manual intervention recommended (not stopping)",
            flush=True,
        )


async def _run_fuse_probe(
    *,
    model: Any,
    step: int,
    val_scenarios: Sequence[RLTaskScenario],
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig,
    train_config: GRPOTrainConfig,
) -> dict[str, float]:
    """Run an on-demand mini-val probe (~50 tasks) for confirm-before-kill.

    Returns a dict with ``format_failure`` and ``hard_violation`` keys suitable
    for ``TrainFuseState.record_probe_result``.  If no val scenarios are
    available, returns an empty dict (probe cannot run → continue per
    "宁可漏杀" principle).
    """

    probe_count = train_config.train_fuse.probe_task_count
    if not val_scenarios or probe_count <= 0:
        print(
            f"[phase6] fuse probe at step {step}: no val scenarios or probe disabled, "
            f"skipping probe (continuing per confirm-before-kill design)",
            flush=True,
        )
        return {}

    # Seeded random sampling: different tasks each step, deterministic for repro.
    import random as _random

    available = list(val_scenarios)
    n_select = min(probe_count, len(available))
    rng = _random.Random(step)
    batch = rng.sample(available, n_select)
    print(
        f"[phase6] fuse probe start step={step} tasks={len(batch)}",
        flush=True,
    )
    groups = await collect_train_groups(
        model=model,
        scenarios=batch,
        simulator=simulator,
        reward_clients=reward_clients,
        rollout_config=rollout_config,
        group_size_k=1,
        step=step,
        split="probe",
    )
    monitoring_metrics = await _log_and_guard_monitoring(
        groups=groups,
        step=step,
        split="probe",
        leak_warn_threshold=train_config.leak_warn_threshold,
        wandb_run=_model_wandb_run(model),
    )
    summary = summarize_art_trajectories(flatten_groups(groups))
    probe_metrics: dict[str, float] = {
        "format_failure": summary.get("rollout/format_failure_rate", 0.0),
        "hard_violation": summary.get("rollout/hard_violation_rate", 0.0),
    }
    print(
        f"[phase6] fuse probe done step={step} "
        f"format_failure={probe_metrics['format_failure']:g} "
        f"hard_violation={probe_metrics['hard_violation']:g}",
        flush=True,
    )
    return {**monitoring_metrics, **probe_metrics}


async def _handle_fuse_probe(
    *,
    fuse_decision: FuseDecision,
    fuse_state: TrainFuseState,
    model: Any,
    step: int,
    val_scenarios: Sequence[RLTaskScenario],
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig,
    train_config: GRPOTrainConfig,
) -> FuseDecision:
    """Execute a mini-val probe when requested and return the final decision.

    If the probe cannot run (no val scenarios), returns the original decision
    unchanged (no stop, per "宁可漏杀" principle).
    """

    if not fuse_decision.probe_requested:
        return fuse_decision

    probe_metrics = await _run_fuse_probe(
        model=model,
        step=step,
        val_scenarios=val_scenarios,
        simulator=simulator,
        reward_clients=reward_clients,
        rollout_config=rollout_config,
        train_config=train_config,
    )
    if not probe_metrics:
        # Probe could not run; continue without stopping
        return FuseDecision(
            triggered=False,
            reasons=(),
            warnings=fuse_decision.warnings,
            missing_metrics=fuse_decision.missing_metrics,
            probe_requested=False,
            telemetry=fuse_decision.telemetry,
        )

    probe_decision = fuse_state.record_probe_result(probe_metrics, step=step)
    record_probe_result(
        probe_decision,
        step=step,
        state_summary=fuse_state.status_summary(),
    )
    if probe_decision.triggered:
        print(
            f"[phase6] fuse probe CONFIRMED breach at step {step}: "
            + "; ".join(probe_decision.reasons),
            flush=True,
        )
    else:
        print(
            f"[phase6] fuse probe PASSED at step {step}, continuing training",
            flush=True,
        )
    return probe_decision


def _numeric_prefixed_telemetry(
    prefix: str,
    telemetry: dict[str, float | str],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, value in telemetry.items():
        if isinstance(value, (bool, int, float)):
            numeric = float(value)
        else:
            continue
        suffix = key.split("/", 1)[1] if key.startswith("fuse/") else key
        out[f"{prefix}/{suffix}"] = numeric
    return out


def _model_wandb_run(model: Any) -> Any | None:
    getter = getattr(model, "_get_wandb_run", None)
    if not callable(getter):
        return None
    try:
        return getter()
    except Exception:  # pragma: no cover - defensive server integration guard
        return None


async def _log_and_guard_monitoring(
    *,
    groups: Sequence[Any],
    step: int,
    split: str,
    leak_warn_threshold: float,
    wandb_run: Any | None = None,
) -> dict[str, float]:
    monitoring_metrics = log_training_monitoring(
        groups=groups,
        step=step,
        split=split,
        wandb_run=wandb_run,
    )
    trajectories = flatten_groups(groups)
    leak_pairs = leak_monitor_pairs_from_trajectories(trajectories)
    if trajectories and not leak_pairs:
        raise RuntimeError(
            "Phase 6 rollout monitoring payload missing; "
            "simulator opening-leak guard would be bypassed"
        )
    if not trajectories:
        return monitoring_metrics
    leak_metrics = monitor_simulator_leaks_for_rollouts(
        leak_pairs,
        warn_threshold=leak_warn_threshold,
        step=step,
        split=split,
        wandb_run=wandb_run,
    )
    monitoring_metrics.update({f"{split}/{key}": value for key, value in leak_metrics.items()})
    if leak_metrics.get("simulator/leak_opening_events", 0.0) > 0:
        raise RuntimeError("simulator opening leak detected; stopping Phase 6 training")
    return monitoring_metrics


def _scenario_sampler_config(
    train_config: GRPOTrainConfig,
    *,
    learnability_pool: LearnabilityPool | None = None,
    v2_route: V2Route | None = None,
) -> ScenarioSamplerConfig:
    if learnability_pool is not None:
        # When learnability pool is enabled, Escalate buckets are formal
        # bucket_weights (not baseline_excluded), boundary canaries are
        # regular buckets (no periodic canary), and the sampler allocates
        # per-step budget across learnability buckets.
        bucket_weights = train_config.variance_aware_bucket_weights
        if bucket_weights is None and v2_route is not None:
            bucket_weights = compute_stratified_weights(v2_route).weights
        f2_enabled = bool(train_config.f2_desat_surface_enabled)
        unit_weights: dict[str, float] = {}
        ineligible_units: frozenset[str] = frozenset()
        if f2_enabled and v2_route is not None:
            f2_fields = build_f2_sampler_config_fields(v2_route)
            unit_weights = dict(f2_fields["unit_sampling_weights"])
            ineligible_units = frozenset(f2_fields["gradient_ineligible_unit_keys"])
        return ScenarioSamplerConfig(
            variance_aware=train_config.variance_aware_sampling,
            target_fraction=train_config.variance_aware_target_fraction,
            baseline_mode=train_config.variance_aware_baseline_mode,
            bucket_weights=bucket_weights or {},
            baseline_excluded_buckets=frozenset(),
            boundary_canary_interval_steps=0,
            boundary_canary_buckets=(),
            seed=train_config.seed,
            learnability_pool_enabled=True,
            learnability_bucket_by_unit_key=learnability_pool.bucket_by_unit_key,
            learnable_fraction=train_config.learnability_learnable_fraction,
            easy_canary_fraction=train_config.learnability_easy_canary_fraction,
            curriculum_bridge_fraction=train_config.learnability_curriculum_bridge_fraction,
            f2_desat_surface_enabled=f2_enabled,
            unit_sampling_weights=unit_weights,
            gradient_ineligible_unit_keys=ineligible_units,
        )
    return ScenarioSamplerConfig(
        variance_aware=train_config.variance_aware_sampling,
        target_fraction=train_config.variance_aware_target_fraction,
        baseline_mode=train_config.variance_aware_baseline_mode,
        bucket_weights=train_config.variance_aware_bucket_weights or {},
        baseline_excluded_buckets=train_config.variance_aware_baseline_excluded_buckets,
        boundary_canary_interval_steps=train_config.variance_aware_boundary_canary_interval_steps,
        boundary_canary_buckets=train_config.variance_aware_boundary_canary_buckets,
        seed=train_config.seed,
    )


def _load_learnability_pool_or_fallback(
    train_config: GRPOTrainConfig,
) -> LearnabilityPool | None:
    """Load the learnability sidecar and build the pool.

    Returns the pool, or None when an explicit legacy fallback is configured
    and the sidecar is missing/malformed.  Raises on any error when fallback
    is not allowed.
    """

    if train_config.learnability_sidecar_path is None:
        if train_config.learnability_allow_legacy_fallback:
            print(
                "[phase6] learnability_pool_enabled but no sidecar path set; "
                "using explicit legacy fallback",
                flush=True,
            )
            return None
        raise SidecarError(
            "learnability_pool_enabled but learnability_sidecar_path is not set; "
            "set learnability_allow_legacy_fallback=True for explicit legacy fallback"
        )

    try:
        sidecar = load_learnability_sidecar(train_config.learnability_sidecar_path)
    except SidecarError as exc:
        if train_config.learnability_allow_legacy_fallback:
            print(
                f"[phase6] learnability sidecar load failed ({exc}); "
                "using explicit legacy fallback",
                flush=True,
            )
            return None
        raise

    pool_config = LearnabilityPoolConfig(
        enabled=True,
        sidecar_path=train_config.learnability_sidecar_path,
        learnable_fraction=train_config.learnability_learnable_fraction,
        easy_canary_fraction=train_config.learnability_easy_canary_fraction,
        curriculum_bridge_fraction=train_config.learnability_curriculum_bridge_fraction,
        require_full_coverage=train_config.learnability_require_full_coverage,
        allow_legacy_fallback=train_config.learnability_allow_legacy_fallback,
        seed=train_config.seed,
    )

    # Load all scenarios (no max_tasks) so the pool can compose 80/10/10.
    all_scenarios = load_rl_task_pool(
        dataset_root=train_config.dataset_root,
        split=train_config.split,
        stream1_task_dir=train_config.stream1_task_dir,
        task_type_filter=train_config.task_type_filter,
        max_tasks=None,
        seed=train_config.seed,
        loan_escalate_min_fraction=train_config.loan_escalate_min_fraction,
    )
    if not all_scenarios:
        raise ValueError("no RL training scenarios loaded for learnability pool")

    try:
        return build_learnability_pool(
            all_scenarios,
            sidecar,
            pool_config,
            target_size=train_config.max_train_tasks,
        )
    except SidecarError as exc:
        if train_config.learnability_allow_legacy_fallback:
            print(
                f"[phase6] learnability pool build failed ({exc}); using explicit legacy fallback",
                flush=True,
            )
            return None
        raise


def _log_learnability_pool_startup(pool: LearnabilityPool) -> None:
    """Print pool metadata at startup for traceability."""

    meta = learnability_pool_metadata(pool)
    print(
        f"[phase6] learnability pool loaded: version={meta['pool_version']} "
        f"sidecar={meta['sidecar_path']} hash={meta['sidecar_hash']}"
        if meta.get("sidecar_hash")
        else f"[phase6] learnability pool loaded: version={meta['pool_version']}",
        flush=True,
    )
    print(
        f"[phase6] pool probe_checkpoint={meta['probe_checkpoint']} "
        f"probe_date={meta['probe_date']} pass_criterion={meta['pass_criterion']}",
        flush=True,
    )
    sampling_params = meta.get("sampling_params")
    if sampling_params:
        print(
            f"[phase6] pool sampling_params={sampling_params}",
            flush=True,
        )
    counts = meta["observed_counts"]
    fractions = meta["observed_fractions"]
    print(
        f"[phase6] pool composition: "
        f"learnable={counts.get('learnable', 0)} ({fractions.get('learnable', 0):.1%}) "
        f"easy_canary={counts.get('easy', 0)} ({fractions.get('easy', 0):.1%}) "
        f"curriculum_bridge={counts.get('curriculum_bridge', 0)} "
        f"({fractions.get('curriculum_bridge', 0):.1%}) "
        f"total={meta['total_scenarios']}",
        flush=True,
    )


def _load_v2_learnability_pool_or_fallback(
    train_config: GRPOTrainConfig,
) -> tuple[V2Route | None, LearnabilityPool | None]:
    """Load the v2 route and build the v2 learnability pool.

    Returns ``(v2_route, pool)``.  ``v2_route`` and ``pool`` are both None
    when an explicit legacy fallback is configured and the route load / pool
    build fails.  Raises on any error when fallback is not allowed.

    Legacy v1 sidecar behavior is unchanged when this function is not called
    (i.e. when ``learnability_v2_route_path`` is None).
    """

    route_path = train_config.learnability_v2_route_path
    if route_path is None:
        if train_config.learnability_allow_legacy_fallback:
            print(
                "[phase6] learnability_pool_enabled with v2 route path unset; "
                "using explicit legacy fallback",
                flush=True,
            )
            return None, None
        raise SidecarError(
            "learnability_pool_enabled but learnability_v2_route_path is not set; "
            "set learnability_allow_legacy_fallback=True for explicit legacy fallback"
        )

    try:
        v2_route = load_v2_route(route_path)
    except SidecarError as exc:
        if train_config.learnability_allow_legacy_fallback:
            print(
                f"[phase6] v2 route load failed ({exc}); using explicit legacy fallback",
                flush=True,
            )
            return None, None
        raise

    pool_config = LearnabilityPoolConfig(
        enabled=True,
        sidecar_path=route_path,
        learnable_fraction=train_config.learnability_learnable_fraction,
        easy_canary_fraction=train_config.learnability_easy_canary_fraction,
        curriculum_bridge_fraction=train_config.learnability_curriculum_bridge_fraction,
        require_full_coverage=train_config.learnability_require_full_coverage,
        allow_legacy_fallback=train_config.learnability_allow_legacy_fallback,
        seed=train_config.seed,
    )

    # Load all scenarios (no max_tasks) so the v2 pool can compose 80/10/10.
    all_scenarios = load_rl_task_pool(
        dataset_root=train_config.dataset_root,
        split=train_config.split,
        stream1_task_dir=train_config.stream1_task_dir,
        task_type_filter=train_config.task_type_filter,
        max_tasks=None,
        seed=train_config.seed,
        loan_escalate_min_fraction=train_config.loan_escalate_min_fraction,
    )
    loaded_task_ids = {scenario.task_id for scenario in all_scenarios}
    t7_task_ids = frozenset(
        row.task_id
        for row in v2_route.rows.values()
        if row.source == "t7"
        and row.task_id not in loaded_task_ids
        and (
            train_config.task_type_filter is None or row.task_type in train_config.task_type_filter
        )
    )
    if t7_task_ids:
        all_scenarios.extend(
            load_manifest_task_scenarios(
                train_config.learnability_v2_t7_task_path,
                train_config.learnability_v2_t7_manifest_path,
                allowed_task_ids=t7_task_ids,
            )
        )
    if not all_scenarios:
        raise ValueError("no RL training scenarios loaded for v2 learnability pool")

    try:
        pool = build_v2_learnability_pool(all_scenarios, v2_route, config=pool_config)
    except SidecarError as exc:
        if train_config.learnability_allow_legacy_fallback:
            print(
                f"[phase6] v2 learnability pool build failed ({exc}); "
                "using explicit legacy fallback",
                flush=True,
            )
            return None, None
        raise
    return v2_route, pool


def _log_v2_learnability_pool_startup(pool: LearnabilityPool, route: V2Route) -> None:
    """Print v2 pool + route metadata at startup for traceability.

    Preserves the v2 route SHA and pool version in startup metadata alongside
    the standard pool composition log.
    """

    _log_learnability_pool_startup(pool)
    print(
        f"[phase6] learnability v2 route: path={route.path} "
        f"sha={route.file_hash} pool_version={route.pool_version} "
        f"rows={len(route.rows)}",
        flush=True,
    )


def _append_v2_selection_audit(
    batch: Sequence[RLTaskScenario],
    route: V2Route,
    *,
    step: int,
    audit_path: Path | None,
    f2_surface: dict[str, Any] | None = None,
) -> float:
    """Append per-task v2 selection audit JSONL rows before each rollout.

    Returns the mean selected probe pass-rate.  Fails closed (raises
    :class:`SidecarError`) if any selected task lacks v2 route metadata, so a
    rollout can never silently proceed without probe provenance.

    When ``f2_surface`` is provided (S3-R2 F2), rows include
    ``gradient_eligible``, ``canary``, and ``sampling_weight``.
    """

    rows = selected_v2_audit_rows(batch, route, step=step, f2_surface=f2_surface)
    mean = float(rows[0]["mean_selected_pass_rate"]) if rows else 0.0
    if audit_path is not None and rows:
        audit_path.parent.mkdir(parents=True, exist_ok=True)
        with audit_path.open("a", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    return mean


def _a4_outcome_rows(
    *,
    groups: Sequence[Any],
    train_groups: Sequence[Any],
    batch: Sequence[RLTaskScenario],
    route: V2Route,
    canary_flags: Sequence[bool],
    step: int,
) -> list[dict[str, Any]]:
    """Build per-group pre-filter outcomes for Amendment A4 residual accounting.

    Matched residual population = gradient-eligible non-canary groups **before**
    zero-variance filtering. Canary is excluded from numerator and denominator.
    Dropped all-pass / all-fail groups remain population members. The legacy
    selection probe is logged only as a diagnostic baseline (selection-conditioned).
    """

    if len(groups) != len(batch) or len(groups) != len(canary_flags):
        raise ValueError(
            "A4 outcome accounting requires 1:1 aligned groups, batch, and canary flags"
        )
    retained_ids = {id(group) for group in train_groups}
    rows: list[dict[str, Any]] = []
    for group, scenario, is_canary in zip(groups, batch, canary_flags, strict=True):
        route_row = route.get(scenario.task_id)
        if route_row is None:
            raise SidecarError(
                f"A4 outcome accounting missing v2 route metadata for task_id={scenario.task_id!r}"
            )
        trajectories = list(getattr(group, "trajectories", []) or [])
        outcomes = [_trajectory_strict_success(trajectory) for trajectory in trajectories]
        unknown_count = sum(outcome is None for outcome in outcomes)
        population_member = bool(is_gradient_eligible(route_row) and not is_canary)
        if population_member and (not trajectories or unknown_count):
            raise SidecarError(
                f"A4 residual population task_id={scenario.task_id!r} has "
                f"trajectory_count={len(trajectories)} unknown_strict_success={unknown_count}"
            )
        success_count = sum(outcome is True for outcome in outcomes)
        rows.append(
            {
                "outer_step": int(step),
                "task_id": scenario.task_id,
                "probe_pass_rate": float(route_row.effective_probe_evidence[2]),
                "probe_k": int(route_row.effective_probe_evidence[0]),
                "probe_success_count": int(route_row.effective_probe_evidence[1]),
                "trajectory_count": len(trajectories),
                "strict_success_count": success_count,
                "strict_success_unknown_count": unknown_count,
                "strict_success_rate": (
                    success_count / len(trajectories) if trajectories else None
                ),
                "gradient_eligible": bool(is_gradient_eligible(route_row)),
                "canary": bool(is_canary),
                "a4_residual_population_member": population_member,
                "retained_for_gradient": id(group) in retained_ids,
                "drop_polarity": _group_drop_polarity(group),
                "a4_population": "gradient_eligible_non_canary_pre_filter",
                "probe_role": "legacy_selection_probe_diagnostic_only",
                "route_sha": route.file_hash,
            }
        )
    return rows


def _a4_residual_metrics(
    *,
    groups: Sequence[Any],
    train_groups: Sequence[Any],
    batch: Sequence[RLTaskScenario],
    route: V2Route,
    canary_flags: Sequence[bool],
) -> dict[str, float]:
    """Matched pre-filter residual metrics (diagnostic; not a primary efficacy gate).

    ``a4_residual/value`` reuses the selection-conditioned probe baseline and is
    therefore explicitly marked diagnostic-only. Primary efficacy under Amendment
    A4 is prospective paired checkpoint evaluation, not this residual.
    """

    rows = _a4_outcome_rows(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
        step=0,
    )
    population = [row for row in rows if row["a4_residual_population_member"]]
    trajectory_count = sum(int(row["trajectory_count"]) for row in population)
    if not population or trajectory_count <= 0:
        raise SidecarError("A4 residual population is empty")
    success_count = sum(int(row["strict_success_count"]) for row in population)
    expected_successes = sum(
        float(row["probe_pass_rate"]) * int(row["trajectory_count"]) for row in population
    )
    strict_success_rate = success_count / trajectory_count
    probe_pass_rate = expected_successes / trajectory_count
    return {
        "a4_residual/submitted_groups": float(len(population)),
        "a4_residual/submitted_trajectories": float(trajectory_count),
        "a4_residual/strict_success_count": float(success_count),
        "a4_residual/strict_success_rate": strict_success_rate,
        "a4_residual/probe_pass_rate_mean": probe_pass_rate,
        "a4_residual/value": strict_success_rate - probe_pass_rate,
        "a4_residual/canary_excluded": 1.0,
        "a4_residual/pre_filter_population": 1.0,
        "a4_residual/includes_dropped_all_pass_all_fail": 1.0,
        "a4_residual/legacy_selection_probe_reused": 1.0,
        "a4_residual/diagnostic_only": 1.0,
    }


def _append_a4_outcome_audit(
    *,
    groups: Sequence[Any],
    train_groups: Sequence[Any],
    batch: Sequence[RLTaskScenario],
    route: V2Route,
    canary_flags: Sequence[bool],
    step: int,
    audit_path: Path,
) -> None:
    """Append pre-filter per-group outcomes so A4 residual can be recomputed exactly."""

    rows = _a4_outcome_rows(
        groups=groups,
        train_groups=train_groups,
        batch=batch,
        route=route,
        canary_flags=canary_flags,
        step=step,
    )
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("a", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def _train_run_metadata(
    *,
    v2_route: V2Route | None,
    learnability_pool: LearnabilityPool | None,
    a4_residual_accounting_enabled: bool = False,
    learnability_outcome_audit_path: Path | None = None,
) -> dict[str, Any]:
    """Build run-history metadata preserving route SHA / pool version."""

    meta: dict[str, Any] = {}
    if v2_route is not None:
        meta["learnability_v2_route_path"] = str(v2_route.path)
        meta["learnability_v2_route_sha"] = v2_route.file_hash
        meta["learnability_v2_pool_version"] = v2_route.pool_version
    elif learnability_pool is not None and learnability_pool.sidecar is not None:
        meta["learnability_sidecar_path"] = str(learnability_pool.sidecar.path)
        meta["learnability_sidecar_sha"] = learnability_pool.sidecar.file_hash
        meta["learnability_pool_version"] = learnability_pool.pool_version
    if a4_residual_accounting_enabled:
        meta["a4_residual_accounting_enabled"] = True
        meta["a4_residual_population"] = "gradient_eligible_non_canary_pre_filter"
        meta["a4_legacy_selection_probe_role"] = "diagnostic_only"
        if learnability_outcome_audit_path is not None:
            meta["learnability_outcome_audit_path"] = str(learnability_outcome_audit_path)
    return meta


def _trajectory_strict_success(traj: Any) -> bool | None:
    """Read the canonical strict pass-criterion signal from a trajectory.

    The signal lives in ``traj.metrics["strict_success"]`` and is set by
    ``trajectory_adapter.reward_metrics`` from ``RewardBreakdown.success_strict``.
    Missing or non-numeric telemetry is reported as unknown and never inflates
    the acceptance-critical all-fail count.
    """

    metrics = dict(getattr(traj, "metrics", {}) or {})
    value = metrics.get("strict_success")
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    return None


def _group_drop_polarity(group: Any) -> str:
    """Classify a zero-variance group by strict-success polarity.

    Per Amendment A1-2, dropped (zero-variance) groups must be split into:
    - ``all_pass``: every trajectory strictly succeeded (saturated, 组内全对).
    - ``all_fail``: every trajectory strictly failed (dead zone, 组内全败).

    Polarity is determined by the strict pass-criterion signal
    (``strict_success`` in trajectory metrics), **not** by reward magnitude: a
    failed trajectory can still earn positive partial reward, so ``reward > 0``
    would misclassify strict-failure groups as ``all_pass``.  The filter/reward
    behaviour is unaffected. Mixed outcomes and missing telemetry are kept
    separate so they cannot inflate the all-fail acceptance metric.
    """

    trajectories = list(getattr(group, "trajectories", []) or [])
    if not trajectories:
        return "unknown"
    outcomes = [_trajectory_strict_success(traj) for traj in trajectories]
    if any(outcome is None for outcome in outcomes):
        return "unknown"
    if all(outcome is True for outcome in outcomes):
        return "all_pass"
    if all(outcome is False for outcome in outcomes):
        return "all_fail"
    return "mixed"


def _batch_canary_flags(
    batch: Sequence[RLTaskScenario],
    *,
    v2_route: V2Route | None,
    sampler_config: ScenarioSamplerConfig,
    f2_enabled: bool,
) -> list[bool]:
    """Per-selected-scenario canary flags (aligned with gather group order).

    When F2/A3 is enabled, easy_canary units are monitoring-only. Without F2,
    returns all-False so historical train paths are unchanged.
    """

    if not f2_enabled:
        return [False] * len(batch)
    flags: list[bool] = []
    for scenario in batch:
        if v2_route is not None:
            row = v2_route.get(scenario.task_id)
            if row is not None:
                flags.append(row.v2_bucket == EASY_CANARY)
                continue
        # Fall back to learnability unit map (v1 easy == canary).
        key = sampling_unit_key(scenario)
        bucket = sampler_config.learnability_bucket_by_unit_key.get(key)
        flags.append(bucket == V1_EASY)
    return flags


def _dynamic_filter_metrics(groups: Sequence[Any], train_groups: Sequence[Any]) -> dict[str, float]:
    total = len(groups)
    kept = len(train_groups)
    dropped = total - kept
    kept_ids = {id(group) for group in train_groups}
    all_pass_dropped = 0
    all_fail_dropped = 0
    mixed_dropped = 0
    unknown_dropped = 0
    for group in groups:
        if id(group) in kept_ids:
            continue
        polarity = _group_drop_polarity(group)
        if polarity == "all_pass":
            all_pass_dropped += 1
        elif polarity == "all_fail":
            all_fail_dropped += 1
        elif polarity == "mixed":
            mixed_dropped += 1
        else:
            unknown_dropped += 1
    return {
        "dynamic_filter/submitted_groups": float(total),
        "dynamic_filter/kept_groups": float(kept),
        "dynamic_filter/dropped_groups": float(dropped),
        "dynamic_filter/drop_rate": (dropped / total) if total else 0.0,
        "dynamic_filter/all_pass_dropped_groups": float(all_pass_dropped),
        "dynamic_filter/all_fail_dropped_groups": float(all_fail_dropped),
        "dynamic_filter/mixed_dropped_groups": float(mixed_dropped),
        "dynamic_filter/unknown_dropped_groups": float(unknown_dropped),
        "dynamic_filter/all_pass_drop_rate": (all_pass_dropped / total) if total else 0.0,
        "dynamic_filter/all_fail_drop_rate": (all_fail_dropped / total) if total else 0.0,
    }


def _a3_gradient_drop_metrics(
    *,
    groups: Sequence[Any],
    train_groups: Sequence[Any],
    canary_flags: Sequence[bool],
) -> dict[str, float]:
    """A3 drop accounting: gates use non-canary only; canary polarity separate.

    ``groups`` must be 1:1 with ``canary_flags`` (gather order). ``train_groups``
    are the non-canary groups that survived zero-variance filtering (may be a
    subset of non-canary submitted groups).
    """

    if len(groups) != len(canary_flags):
        raise ValueError(f"canary_flags length {len(canary_flags)} != groups length {len(groups)}")
    kept_ids = {id(group) for group in train_groups}
    grad_submitted = 0
    grad_kept = 0
    grad_all_pass = 0
    grad_all_fail = 0
    canary_submitted = 0
    canary_all_pass = 0
    canary_all_fail = 0
    canary_mixed = 0
    canary_unknown = 0
    for group, is_canary in zip(groups, canary_flags, strict=True):
        polarity = _group_drop_polarity(group)
        if is_canary:
            canary_submitted += 1
            # Canary never enters train_groups under A3; classify by polarity.
            if polarity == "all_pass":
                canary_all_pass += 1
            elif polarity == "all_fail":
                canary_all_fail += 1
            elif polarity == "mixed":
                canary_mixed += 1
            else:
                # Non-zero-variance canary still "dropped" from gradient by design.
                canary_unknown += 1
            continue
        grad_submitted += 1
        if id(group) in kept_ids:
            grad_kept += 1
            continue
        if polarity == "all_pass":
            grad_all_pass += 1
        elif polarity == "all_fail":
            grad_all_fail += 1
    grad_dropped = grad_submitted - grad_kept
    return {
        # Gate-facing metrics (A3): non-canary numerator/denominator only.
        "dynamic_filter/gradient_submitted_groups": float(grad_submitted),
        "dynamic_filter/gradient_kept_groups": float(grad_kept),
        "dynamic_filter/gradient_dropped_groups": float(grad_dropped),
        "dynamic_filter/gradient_drop_rate": (
            (grad_dropped / grad_submitted) if grad_submitted else 0.0
        ),
        "dynamic_filter/gradient_all_pass_dropped_groups": float(grad_all_pass),
        "dynamic_filter/gradient_all_fail_dropped_groups": float(grad_all_fail),
        "dynamic_filter/gradient_all_pass_drop_rate": (
            (grad_all_pass / grad_submitted) if grad_submitted else 0.0
        ),
        "dynamic_filter/gradient_all_fail_drop_rate": (
            (grad_all_fail / grad_submitted) if grad_submitted else 0.0
        ),
        # Canary monitoring (excluded from gates).
        "dynamic_filter/canary_submitted_groups": float(canary_submitted),
        "dynamic_filter/canary_all_pass_groups": float(canary_all_pass),
        "dynamic_filter/canary_all_fail_groups": float(canary_all_fail),
        "dynamic_filter/canary_mixed_or_trainable_groups": float(canary_mixed + canary_unknown),
        "dynamic_filter/canary_all_pass_rate": (
            (canary_all_pass / canary_submitted) if canary_submitted else 0.0
        ),
        "dynamic_filter/canary_all_fail_rate": (
            (canary_all_fail / canary_submitted) if canary_submitted else 0.0
        ),
        "dynamic_filter/a3_canary_excluded_from_drop_gates": 1.0,
    }


def _train_step_metrics(
    *,
    groups: Sequence[Any],
    train_groups: Sequence[Any],
    batch: Sequence[RLTaskScenario],
    sampler_config: ScenarioSamplerConfig,
    epsilon: float,
    learnability_pool: LearnabilityPool | None = None,
    v2_route: V2Route | None = None,
    canary_flags: Sequence[bool] | None = None,
    gradient_groups: Sequence[Any] | None = None,
    a4_residual_accounting_enabled: bool = False,
) -> dict[str, float]:
    # Overall observational metrics over all gathered groups. When A3/F2 is
    # active, ``train_groups`` only contains non-canary kept groups, so the
    # stock "kept" counts under-count canary (by design — canary is not trained).
    metrics = _dynamic_filter_metrics(groups, train_groups)
    metrics.update(_dynamic_filter_bucket_metrics(groups, train_groups))
    metrics.update(sampler_config_metrics(sampler_config))
    metrics.update(selected_bucket_metrics(batch))
    metrics.update(_reward_shadow_dynamic_filter_metrics(groups, epsilon=epsilon))
    if canary_flags is not None and any(canary_flags):
        metrics.update(
            _a3_gradient_drop_metrics(
                groups=groups,
                train_groups=train_groups,
                canary_flags=canary_flags,
            )
        )
        metrics["dynamic_filter/canary_selected_count"] = float(sum(1 for c in canary_flags if c))
    if gradient_groups is not None:
        metrics["dynamic_filter/gradient_surface_submitted"] = float(len(gradient_groups))
    if learnability_pool is not None:
        metrics.update(selected_learnability_metrics(batch, learnability_pool.bucket_by_unit_key))
        metrics.update(learnability_pool_metrics(learnability_pool))
    if v2_route is not None:
        metrics["sampler/learnability/v2_selected_probe_pass_rate_mean"] = (
            selected_v2_probe_pass_rate_mean(batch, v2_route)
        )
    if a4_residual_accounting_enabled:
        if v2_route is None or canary_flags is None:
            raise SidecarError("A4 residual accounting requires v2 route and canary flags")
        metrics.update(
            _a4_residual_metrics(
                groups=groups,
                train_groups=train_groups,
                batch=batch,
                route=v2_route,
                canary_flags=canary_flags,
            )
        )
    return metrics


def _dynamic_filter_bucket_metrics(
    groups: Sequence[Any], train_groups: Sequence[Any]
) -> dict[str, float]:
    kept_ids = {id(group) for group in train_groups}
    submitted: dict[tuple[str, str], int] = {}
    kept: dict[tuple[str, str], int] = {}
    all_pass_dropped: dict[tuple[str, str], int] = {}
    all_fail_dropped: dict[tuple[str, str], int] = {}
    mixed_dropped: dict[tuple[str, str], int] = {}
    unknown_dropped: dict[tuple[str, str], int] = {}
    for group in groups:
        bucket = _group_bucket(group)
        submitted[bucket] = submitted.get(bucket, 0) + 1
        if id(group) in kept_ids:
            kept[bucket] = kept.get(bucket, 0) + 1
        else:
            polarity = _group_drop_polarity(group)
            if polarity == "all_pass":
                all_pass_dropped[bucket] = all_pass_dropped.get(bucket, 0) + 1
            elif polarity == "all_fail":
                all_fail_dropped[bucket] = all_fail_dropped.get(bucket, 0) + 1
            elif polarity == "mixed":
                mixed_dropped[bucket] = mixed_dropped.get(bucket, 0) + 1
            else:
                unknown_dropped[bucket] = unknown_dropped.get(bucket, 0) + 1
    metrics: dict[str, float] = {}
    for (task_type, expected), total in sorted(submitted.items()):
        kept_count = kept.get((task_type, expected), 0)
        dropped = total - kept_count
        prefix = f"dynamic_filter_bucket/{task_type}/{expected}"
        metrics[f"{prefix}/submitted_groups"] = float(total)
        metrics[f"{prefix}/kept_groups"] = float(kept_count)
        metrics[f"{prefix}/dropped_groups"] = float(dropped)
        metrics[f"{prefix}/drop_rate"] = dropped / total if total else 0.0
        metrics[f"{prefix}/all_pass_dropped_groups"] = float(
            all_pass_dropped.get((task_type, expected), 0)
        )
        metrics[f"{prefix}/all_fail_dropped_groups"] = float(
            all_fail_dropped.get((task_type, expected), 0)
        )
        metrics[f"{prefix}/mixed_dropped_groups"] = float(
            mixed_dropped.get((task_type, expected), 0)
        )
        metrics[f"{prefix}/unknown_dropped_groups"] = float(
            unknown_dropped.get((task_type, expected), 0)
        )
    return metrics


def _reward_shadow_dynamic_filter_metrics(
    groups: Sequence[Any], *, epsilon: float
) -> dict[str, float]:
    v1_stds: list[float] = []
    v2_stds: list[float] = []
    v1_kept = 0
    v2_kept = 0
    v1_drop_v2_keep = 0
    v1_keep_v2_drop = 0
    bucket_counts: dict[tuple[str, str], dict[str, int]] = {}
    for group in groups:
        trajectories = list(getattr(group, "trajectories", []) or [])
        if not trajectories:
            continue
        actual_rewards = [float(getattr(traj, "reward", 0.0)) for traj in trajectories]
        v2_rewards = _metric_rewards(trajectories, "reward_v2_total", actual_rewards)
        v1_rewards = _metric_rewards(trajectories, "reward_v1_shadow_total", actual_rewards)
        v1_stds.append(_std(v1_rewards))
        v2_stds.append(_std(v2_rewards))
        keep_v1 = should_keep_group(v1_rewards, epsilon=epsilon)
        keep_v2 = should_keep_group(v2_rewards, epsilon=epsilon)
        v1_kept += int(keep_v1)
        v2_kept += int(keep_v2)
        v1_drop_v2_keep += int((not keep_v1) and keep_v2)
        v1_keep_v2_drop += int(keep_v1 and (not keep_v2))
        bucket = _group_bucket(group)
        counts = bucket_counts.setdefault(
            bucket,
            {"total": 0, "v1_kept": 0, "v2_kept": 0, "v1_drop_v2_keep": 0, "v1_keep_v2_drop": 0},
        )
        counts["total"] += 1
        counts["v1_kept"] += int(keep_v1)
        counts["v2_kept"] += int(keep_v2)
        counts["v1_drop_v2_keep"] += int((not keep_v1) and keep_v2)
        counts["v1_keep_v2_drop"] += int(keep_v1 and (not keep_v2))
    total = len(v1_stds)
    metrics = {
        "reward_shadow/v1_group_std_mean": sum(v1_stds) / total if total else 0.0,
        "reward_shadow/v1_group_std_min": min(v1_stds) if v1_stds else 0.0,
        "reward_shadow/v1_group_std_max": max(v1_stds) if v1_stds else 0.0,
        "reward_shadow/v2_group_std_mean": sum(v2_stds) / total if total else 0.0,
        "reward_shadow/v2_group_std_min": min(v2_stds) if v2_stds else 0.0,
        "reward_shadow/v2_group_std_max": max(v2_stds) if v2_stds else 0.0,
        "reward_shadow/v1_kept_groups": float(v1_kept),
        "reward_shadow/v1_dropped_groups": float(total - v1_kept),
        "reward_shadow/v1_drop_rate": ((total - v1_kept) / total) if total else 0.0,
        "reward_shadow/v2_kept_groups": float(v2_kept),
        "reward_shadow/v2_dropped_groups": float(total - v2_kept),
        "reward_shadow/v2_drop_rate": ((total - v2_kept) / total) if total else 0.0,
        "reward_shadow/v1_drop_v2_keep_groups": float(v1_drop_v2_keep),
        "reward_shadow/v1_keep_v2_drop_groups": float(v1_keep_v2_drop),
    }
    for (task_type, expected), counts in sorted(bucket_counts.items()):
        total_bucket = counts["total"]
        prefix = f"reward_shadow_bucket/{task_type}/{expected}"
        metrics[f"{prefix}/v1_drop_rate"] = (
            (total_bucket - counts["v1_kept"]) / total_bucket if total_bucket else 0.0
        )
        metrics[f"{prefix}/v2_drop_rate"] = (
            (total_bucket - counts["v2_kept"]) / total_bucket if total_bucket else 0.0
        )
        metrics[f"{prefix}/v1_drop_v2_keep_groups"] = float(counts["v1_drop_v2_keep"])
        metrics[f"{prefix}/v1_keep_v2_drop_groups"] = float(counts["v1_keep_v2_drop"])
    return metrics


def _metric_rewards(
    trajectories: Sequence[Any], key: str, fallback: Sequence[float]
) -> list[float]:
    out: list[float] = []
    for idx, traj in enumerate(trajectories):
        metrics = dict(getattr(traj, "metrics", {}) or {})
        value = metrics.get(key)
        out.append(float(value) if isinstance(value, (int, float)) else float(fallback[idx]))
    return out


def _group_bucket(group: Any) -> tuple[str, str]:
    trajectories = list(getattr(group, "trajectories", []) or [])
    if not trajectories:
        return ("unknown", "unknown")
    metadata = dict(getattr(trajectories[0], "metadata", {}) or {})
    return (
        str(metadata.get("task_type") or "unknown"),
        str(metadata.get("expected_terminal_action") or "unknown"),
    )


def _std(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    variance = sum((value - mean) ** 2 for value in values) / len(values)
    return float(variance**0.5)


async def _maybe_log_val_rollouts(
    *,
    model: Any,
    step: int,
    scenarios: Sequence[RLTaskScenario],
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig,
    train_config: GRPOTrainConfig,
) -> dict[str, float]:
    if not scenarios or train_config.val_interval_steps <= 0:
        return {}
    if step % train_config.val_interval_steps != 0:
        return {}
    batch = select_step_scenarios(
        scenarios,
        step=step,
        groups_per_step=train_config.val_groups_per_step,
    )
    groups = await collect_train_groups(
        model=model,
        scenarios=batch,
        simulator=simulator,
        reward_clients=reward_clients,
        rollout_config=rollout_config,
        group_size_k=1,
        step=step,
        split="val",
    )
    monitoring_metrics = await _log_and_guard_monitoring(
        groups=groups,
        step=step,
        split="val",
        leak_warn_threshold=train_config.leak_warn_threshold,
        wandb_run=_model_wandb_run(model),
    )
    summary = summarize_art_trajectories(flatten_groups(groups))
    metrics = {
        "training_step": float(step),
        "strict_success": summary.get("rollout/strict_success_rate", 0.0),
        "hard_violation": summary.get("rollout/hard_violation_rate", 0.0),
        "format_failure": summary.get("rollout/format_failure_rate", 0.0),
    }
    await model.log(groups, metrics=metrics, step=step, split="val")
    return {**monitoring_metrics, **{f"val/{key}": value for key, value in metrics.items()}}


async def _maybe_cleanup_checkpoints(
    model: Any,
    *,
    step: int,
    train_config: GRPOTrainConfig,
    skip_cleanup: bool = False,
) -> None:
    interval = train_config.checkpoint_cleanup_interval_steps
    if interval <= 0 or step % interval != 0:
        return
    if skip_cleanup:
        print(
            f"[phase6] skipping checkpoint cleanup at step {step} "
            "due to active quality breach (preserving last clean checkpoint)",
            flush=True,
        )
        return
    delete_checkpoints = getattr(model, "delete_checkpoints", None)
    if not callable(delete_checkpoints):
        return
    result = delete_checkpoints(best_checkpoint_metric=train_config.checkpoint_cleanup_metric)
    if hasattr(result, "__await__"):
        await result


def _parse_task_type_filter(values: list[str] | None) -> set[str] | None:
    if not values:
        return None
    out: set[str] = set()
    for value in values:
        out.update(part.strip() for part in value.split(",") if part.strip())
    return out or None


def _cli() -> int:
    """Minimal CLI skeleton; server code supplies simulator/reward clients in Python.

    Reward clients require local model/API credentials, so the production launch
    script should import ``train_grpo`` and pass constructed clients instead of
    relying on this placeholder CLI.
    """

    parser = argparse.ArgumentParser(description="Phase 6 ART GRPO training helpers")
    parser.add_argument("--dataset-root", default="phase3/datasets/stream1_v1.0")
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--name", default="agent-grpo")
    parser.add_argument("--project", default="agentic-gov-phase6")
    parser.add_argument("--train-steps", type=int, default=2)
    parser.add_argument("--groups-per-step", type=int, default=8)
    parser.add_argument("--group-size-k", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--task-type", action="append")
    args = parser.parse_args()
    raise SystemExit(
        "Use phase6.art.train_grpo.train_grpo() from a server launch script so "
        "simulator and reward_clients can be provided explicitly. Parsed config: "
        f"{args!r}"
    )


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "GRPOTrainConfig",
    "collect_train_groups",
    "filter_zero_variance_groups",
    "reward_variance",
    "select_step_scenarios",
    "should_keep_group",
    "should_skip_art_close_on_failure",
    "should_skip_art_close_on_success",
    "train_grpo",
]
