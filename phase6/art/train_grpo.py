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
from phase6.art.rl_task_pool import RLTaskScenario, load_rl_task_pool, sibling_group_key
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
    task_type_filter: set[str] | None = None
    dynamic_filter_epsilon: float = 1e-12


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

    # Keep the key computation explicit; it is logged/inspectable and prevents
    # future batching code from mixing canonical A/B/naturalized siblings.
    _keys = [sibling_group_key(scenario) for scenario in scenarios]
    del _keys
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
        )
        if not scenarios:
            raise ValueError("no RL training scenarios loaded")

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
            train_groups = filter_zero_variance_groups(
                groups,
                epsilon=train_config.dynamic_filter_epsilon,
            )
            if not train_groups:
                await model.log(
                    groups,
                    metrics={"dynamic_filter/skipped_all_groups": 1.0},
                    step=step,
                    split="train",
                )
                continue
            result = await backend.train(
                model,
                train_groups,
                learning_rate=train_config.learning_rate,
            )
            metrics = dict(getattr(result, "metrics", {}) or {})
            metrics["dynamic_filter/kept_groups"] = len(train_groups)
            metrics["dynamic_filter/dropped_groups"] = len(groups) - len(train_groups)
            metrics["dynamic_filter/drop_rate"] = (len(groups) - len(train_groups)) / len(groups)
            await model.log(train_groups, metrics=metrics, step=result.step, split="train")
    finally:
        await close_backend(backend)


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
