"""Runtime glue from EpisodeResult to Phase 5 reward breakdown."""

from __future__ import annotations

from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.schemas import RewardBreakdown, RewardConfig, RewardV3ConfigBinding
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
    v3_config_binding: RewardV3ConfigBinding | None = None,
    expected_v3_config_binding_id: str | None = None,
) -> RewardBreakdown:
    """Compute reward and attach it to both EpisodeResult and Trajectory JSON."""

    breakdown = compute_reward(
        episode_result,
        task,
        config=config,
        nli_checker=nli_checker,
        adjudicator=adjudicator,
        nli_bundle=nli_bundle,
        v3_config_binding=v3_config_binding,
        expected_v3_config_binding_id=expected_v3_config_binding_id,
    )
    episode_result.reward_breakdown = breakdown
    episode_result.trajectory.reward_breakdown = breakdown.model_dump(mode="json")
    return breakdown
