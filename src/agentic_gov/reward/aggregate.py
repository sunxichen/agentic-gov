"""Aggregate Phase 5 reward calculator."""

from __future__ import annotations

from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.verifier.hybrid import AdjudicatorClient
from agentic_gov.verifier.nli import NliChecker, ThresholdBundle

from .complete import compute_r_complete
from .config import default_reward_config
from .disclosure import compute_r_disclosure
from .efficiency import compute_efficiency
from .escalate import compute_r_escalate
from .hard_violation import compute_hard_violation
from .schemas import RewardBreakdown, RewardConfig


def compute_reward(
    episode_result: EpisodeResult,
    task: CanonicalTask,
    *,
    config: RewardConfig | None = None,
    nli_checker: NliChecker,
    adjudicator: AdjudicatorClient | None = None,
    nli_bundle: ThresholdBundle | None = None,
) -> RewardBreakdown:
    """Map one EpisodeResult to a structured Phase 5 RewardBreakdown."""

    cfg = config or default_reward_config()
    hard = compute_hard_violation(episode_result)
    complete = compute_r_complete(task, episode_result.actual_final_state)
    disclosure = compute_r_disclosure(
        task,
        episode_result.trajectory,
        nli_checker,
        adjudicator=adjudicator,
        bundle=nli_bundle,
    )
    escalate = compute_r_escalate(task, episode_result.terminated_by)
    efficiency = compute_efficiency(episode_result, task, cfg)

    if hard.hard_violation:
        r_total = 0.0
    else:
        r_total = (
            cfg.weight_complete * complete.score
            + cfg.weight_disclosure * disclosure.score
            + cfg.weight_escalate * escalate.score
            + cfg.weight_turns * efficiency.p_turns
            + cfg.weight_failed_calls * efficiency.p_failed_calls
        )
    success_strict = bool(
        complete.score == 1.0 and disclosure.score == 1.0 and not hard.hard_violation
    )
    weights = {
        "R_complete": cfg.weight_complete,
        "R_disclosure": cfg.weight_disclosure,
        "R_escalate": cfg.weight_escalate,
        "P_turns": cfg.weight_turns,
        "P_failed_calls": cfg.weight_failed_calls,
    }
    diagnostics = {
        "task_type": task.task_type,
        "expected_terminal_action": task.metadata.expected_terminal_action,
        "actual_terminal_action": episode_result.terminated_by,
        "format_failure": hard.format_failure,
        "disclosure_by_concept": [row.model_dump(mode="json") for row in disclosure.concepts],
        "nli_bundle_sha256": cfg.nli_bundle_sha256,
    }
    return RewardBreakdown(
        r_total=r_total,
        success_strict=success_strict,
        r_complete=complete.score,
        r_disclosure=disclosure.score,
        r_escalate=escalate.score,
        p_turns=efficiency.p_turns,
        p_failed_calls=efficiency.p_failed_calls,
        hard_violation=hard.hard_violation,
        complete=complete,
        disclosure=disclosure,
        escalate=escalate,
        efficiency=efficiency,
        hard_violation_detail=hard,
        weights=weights,
        diagnostics=diagnostics,
    )
