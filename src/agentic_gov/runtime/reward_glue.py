"""Runtime glue from EpisodeResult to Phase 5 reward breakdown."""

from __future__ import annotations

from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.schemas import RewardBreakdown, RewardConfig
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.verifier.hybrid import AdjudicatorClient
from agentic_gov.verifier.nli import NliChecker, ThresholdBundle


def attach_reward_breakdown(
    episode_result: EpisodeResult,
    task: CanonicalTask,
    *,
    nli_checker: NliChecker,
    adjudicator: AdjudicatorClient | None = None,
    nli_bundle: ThresholdBundle | None = None,
    config: RewardConfig | None = None,
) -> RewardBreakdown:
    """Compute reward and attach it to both EpisodeResult and Trajectory JSON."""

    breakdown = compute_reward(
        episode_result,
        task,
        config=config,
        nli_checker=nli_checker,
        adjudicator=adjudicator,
        nli_bundle=nli_bundle,
    )
    episode_result.reward_breakdown = breakdown
    episode_result.trajectory.reward_breakdown = breakdown.model_dump(mode="json")
    return breakdown
