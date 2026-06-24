"""Phase 6 GRPO training loop on OpenPipe ART.

The functions in this file are server-facing.  They still keep imports lazy so
``ruff``/unit tests can run on the local Mac environment without ART installed.
"""

from __future__ import annotations

import argparse
import asyncio
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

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
)
from phase6.art.rollout import RewardClients, RolloutConfig, rollout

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

    if not scenarios:
        return []
    start = (step * groups_per_step) % len(scenarios)
    return [scenarios[(start + idx) % len(scenarios)] for idx in range(groups_per_step)]


def configure_agent_request_limiter(config: RolloutConfig) -> RolloutConfig:
    """Optionally limit concurrent ART inference requests for runtime debugging."""

    limit = int(os.getenv("AGENT_MAX_CONCURRENT_REQUESTS", "0"))
    if limit > 0 and config.agent_request_limiter is None:
        config.agent_request_limiter = asyncio.Semaphore(limit)
    return config


async def collect_train_groups(
    *,
    model: Any,
    scenarios: Sequence[RLTaskScenario],
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig,
    group_size_k: int,
) -> list[Any]:
    """Collect ART trajectory groups for selected scenarios."""

    try:
        import art  # type: ignore[import-not-found]
    except ImportError as exc:  # pragma: no cover - server-only dependency
        raise RuntimeError("collect_train_groups requires openpipe-art") from exc

    # Each ART TrajectoryGroup below is K rollouts of one scenario, so canonical
    # A/B and naturalized siblings are already isolated across groups.  Do not
    # add pair-aware co-scheduling unless contrast-set eval shows boundary collapse.
    rollout_config = configure_agent_request_limiter(rollout_config)

    groups = await art.gather_trajectory_groups(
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
    )
    return cast(list[Any], groups)


async def train_grpo(
    *,
    model_config: Phase6ModelConfig,
    backend_config: Phase6BackendConfig,
    train_config: GRPOTrainConfig,
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig | None = None,
) -> None:
    """Run the Phase 6 ART GRPO loop on the CUDA server."""

    rollout_cfg = rollout_config or RolloutConfig()
    model, backend = await register_model_with_backend(model_config, backend_config)
    try:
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

        start_step = await model.get_step()
        for step in range(start_step, train_config.train_steps):
            batch = select_step_scenarios(
                scenarios,
                step=step,
                groups_per_step=train_config.groups_per_step,
            )
            groups = await collect_train_groups(
                model=model,
                scenarios=batch,
                simulator=simulator,
                reward_clients=reward_clients,
                rollout_config=rollout_cfg,
                group_size_k=train_config.group_size_k,
            )
            await _log_and_guard_monitoring(
                groups=groups,
                step=step,
                split="train",
                leak_warn_threshold=train_config.leak_warn_threshold,
                wandb_run=_model_wandb_run(model),
            )
            train_groups = filter_zero_variance_groups(
                groups,
                epsilon=train_config.dynamic_filter_epsilon,
            )
            if not train_groups:
                dynamic_metrics = _dynamic_filter_metrics(groups, train_groups)
                dynamic_metrics["dynamic_filter/skipped_all_groups"] = 1.0
                await model.log(
                    groups,
                    metrics=dynamic_metrics,
                    step=step,
                    split="train",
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
                await _maybe_cleanup_checkpoints(model, step=step, train_config=train_config)
                continue
            result = await backend.train(
                model,
                train_groups,
                learning_rate=train_config.learning_rate,
                kl_penalty_coef=train_config.kl_penalty_coef,
            )
            metrics = dict(getattr(result, "metrics", {}) or {})
            metrics.update(_dynamic_filter_metrics(groups, train_groups))
            await model.log(train_groups, metrics=metrics, step=result.step, split="train")
            await _maybe_log_val_rollouts(
                model=model,
                step=result.step,
                scenarios=val_scenarios,
                simulator=simulator,
                reward_clients=reward_clients,
                rollout_config=rollout_cfg,
                train_config=train_config,
            )
            await _maybe_cleanup_checkpoints(model, step=result.step, train_config=train_config)
    finally:
        await close_backend(backend)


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
) -> None:
    log_training_monitoring(groups=groups, step=step, split=split, wandb_run=wandb_run)
    trajectories = flatten_groups(groups)
    leak_pairs = leak_monitor_pairs_from_trajectories(trajectories)
    if trajectories and not leak_pairs:
        raise RuntimeError(
            "Phase 6 rollout monitoring payload missing; "
            "simulator opening-leak guard would be bypassed"
        )
    if not trajectories:
        return
    leak_metrics = monitor_simulator_leaks_for_rollouts(
        leak_pairs,
        warn_threshold=leak_warn_threshold,
        step=step,
        split=split,
        wandb_run=wandb_run,
    )
    if leak_metrics.get("simulator/leak_opening_events", 0.0) > 0:
        raise RuntimeError("simulator opening leak detected; stopping Phase 6 training")


def _dynamic_filter_metrics(groups: Sequence[Any], train_groups: Sequence[Any]) -> dict[str, float]:
    total = len(groups)
    kept = len(train_groups)
    dropped = total - kept
    return {
        "dynamic_filter/kept_groups": float(kept),
        "dynamic_filter/dropped_groups": float(dropped),
        "dynamic_filter/drop_rate": (dropped / total) if total else 0.0,
    }


async def _maybe_log_val_rollouts(
    *,
    model: Any,
    step: int,
    scenarios: Sequence[RLTaskScenario],
    simulator: Any,
    reward_clients: RewardClients,
    rollout_config: RolloutConfig,
    train_config: GRPOTrainConfig,
) -> None:
    if not scenarios or train_config.val_interval_steps <= 0:
        return
    if step % train_config.val_interval_steps != 0:
        return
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
    )
    await _log_and_guard_monitoring(
        groups=groups,
        step=step,
        split="val",
        leak_warn_threshold=train_config.leak_warn_threshold,
        wandb_run=_model_wandb_run(model),
    )
    summary = summarize_art_trajectories(flatten_groups(groups))
    metrics = {
        "strict_success": summary.get("rollout/strict_success_rate", 0.0),
        "hard_violation": summary.get("rollout/hard_violation_rate", 0.0),
        "format_failure": summary.get("rollout/format_failure_rate", 0.0),
    }
    await model.log(groups, metrics=metrics, step=step, split="val")


async def _maybe_cleanup_checkpoints(
    model: Any,
    *,
    step: int,
    train_config: GRPOTrainConfig,
) -> None:
    interval = train_config.checkpoint_cleanup_interval_steps
    if interval <= 0 or step % interval != 0:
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
    "train_grpo",
]
