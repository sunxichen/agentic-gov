"""Aggregate Phase 5/6 reward calculator."""

from __future__ import annotations

from typing import Any

from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.verifier.hybrid import AdjudicatorClient
from agentic_gov.verifier.nli import NliChecker, ThresholdBundle

from .complete import compute_r_complete
from .config import default_reward_config, frozen_v2_bundle_sha256
from .disclosure import compute_r_disclosure
from .efficiency import compute_efficiency
from .escalate import compute_r_escalate
from .hard_violation import compute_hard_violation
from .schemas import (
    CompleteRewardResult,
    DisclosureRewardResult,
    EfficiencyRewardResult,
    EscalateRewardResult,
    RewardBreakdown,
    RewardConfig,
    RewardV3ConfigBinding,
)
from .terminal import compute_r_terminal_from_episode
from .v3_config_binding import (
    V3_REWARD_FORMULA_VERSION,
    resolve_v3_frozen_nli_bundle,
    validate_v3_config_binding,
)


def compute_reward(
    episode_result: EpisodeResult,
    task: CanonicalTask,
    *,
    config: RewardConfig | None = None,
    nli_checker: NliChecker,
    adjudicator: AdjudicatorClient | None = None,
    nli_bundle: ThresholdBundle | None = None,
    v3_config_binding: RewardV3ConfigBinding | None = None,
    expected_v3_config_binding_id: str | None = None,
) -> RewardBreakdown:
    """Map one EpisodeResult to a structured RewardBreakdown."""

    cfg = config or default_reward_config()
    is_v3 = cfg.reward_formula_version == V3_REWARD_FORMULA_VERSION
    if is_v3:
        # Do this before any verifier work so unbound or incorrectly bound v3
        # cannot trigger NLI checking or provider-backed adjudication.
        validate_v3_config_binding(
            cfg,
            v3_config_binding,
            expected_binding_id=expected_v3_config_binding_id,
        )
        v3_nli_bundle = resolve_v3_frozen_nli_bundle(cfg, nli_bundle)
    elif v3_config_binding is not None or expected_v3_config_binding_id is not None:
        raise ValueError("v3 config binding inputs are invalid for a v1/v2 reward calculation")
    else:
        v3_nli_bundle = None

    hard = compute_hard_violation(episode_result)
    complete = compute_r_complete(task, episode_result.actual_final_state)
    disclosure = compute_r_disclosure(
        task,
        episode_result.trajectory,
        nli_checker,
        adjudicator=adjudicator,
        bundle=v3_nli_bundle if is_v3 else nli_bundle,
    )
    # Escalation remains v3 telemetry only.  Keep malformed reported terminal
    # evidence from escaping the v3 terminal verifier through this legacy model.
    escalation_actual = (
        episode_result.terminated_by
        if not is_v3 or isinstance(episode_result.terminated_by, str)
        else None
    )
    escalate = compute_r_escalate(task, escalation_actual)
    efficiency = compute_efficiency(episode_result, task, cfg)

    v1_total = _compute_v1_total(cfg, complete, disclosure, escalate, efficiency)
    v2_total = _compute_v2_quality_ceiling_1_total(
        cfg, task, complete, disclosure, escalate, efficiency
    )
    terminal = (
        compute_r_terminal_from_episode(task.metadata.expected_terminal_action, episode_result)
        if is_v3
        else None
    )
    r_complete = complete.score * terminal.score if terminal is not None else complete.score

    if hard.hard_violation:
        r_total = 0.0
        v1_shadow_total = 0.0
        v2_shadow_total = 0.0
    elif cfg.reward_formula_version == "phase5_reward_v1":
        r_total = v1_total
        v1_shadow_total = v1_total
        v2_shadow_total = v2_total
    elif cfg.reward_formula_version == "phase6_reward_v2_quality_ceiling_1":
        r_total = v2_total
        v1_shadow_total = v1_total
        v2_shadow_total = v2_total
    elif is_v3:
        r_total = _compute_v3_total(r_complete, disclosure, efficiency)
        v1_shadow_total = v1_total
        v2_shadow_total = v2_total
    else:  # pragma: no cover - pydantic Literal should reject this first
        raise ValueError(f"unsupported reward formula: {cfg.reward_formula_version!r}")

    if terminal is None:
        success_strict = bool(
            complete.score == 1.0 and disclosure.score == 1.0 and not hard.hard_violation
        )
    else:
        success_strict = bool(
            complete.score == 1.0
            and terminal.score == 1.0
            and r_complete == 1.0
            and disclosure.score == 1.0
            and not hard.hard_violation
            and not hard.format_failure
        )
    weights = _effective_weights(cfg, task)
    diagnostics: dict[str, Any] = {
        "task_type": task.task_type,
        "expected_terminal_action": task.metadata.expected_terminal_action,
        "actual_terminal_action": episode_result.terminated_by,
        "format_failure": hard.format_failure,
        "disclosure_by_concept": [row.model_dump(mode="json") for row in disclosure.concepts],
        "nli_bundle_sha256": frozen_v2_bundle_sha256() if is_v3 else cfg.nli_bundle_sha256,
        "reward_formula_version": cfg.reward_formula_version,
    }
    if cfg.reward_formula_version == "phase6_reward_v2_quality_ceiling_1":
        diagnostics.update(
            {
                "reward_v1_shadow_total": v1_shadow_total,
                "reward_v2_total": v2_shadow_total,
                "reward_delta_v2_minus_v1": v2_shadow_total - v1_shadow_total,
            }
        )
    elif terminal is not None:
        assert v3_config_binding is not None  # validated above
        diagnostics.update(
            {
                "r_state": complete.score,
                "r_terminal": terminal.score,
                "r_complete": r_complete,
                "expected_terminal_action": terminal.expected_terminal_action,
                "actual_terminal_action": terminal.actual_terminal_action,
                "terminal_validity_reason": terminal.validity_reason,
                "terminal_raw_actual_type": terminal.raw_actual_type,
                "raw_actual_terminal_action": terminal.raw_actual_terminal_action,
                "raw_structured_terminal_action": terminal.raw_structured_terminal_action,
                "terminal_structured_evidence_status": terminal.structured_evidence_status,
                "config_sha256": v3_config_binding.config_sha256,
                "v3_config_binding_id": v3_config_binding.binding_id,
                "v3_canonical_config_json": v3_config_binding.canonical_config_json,
                "reward_v1_shadow_total": v1_shadow_total,
                "reward_v2_shadow_total": v2_shadow_total,
                "reward_v3_total": r_total,
                "reward_delta_v3_minus_v1": r_total - v1_shadow_total,
                "reward_delta_v3_minus_v2": r_total - v2_shadow_total,
            }
        )
    return RewardBreakdown(
        reward_version=cfg.reward_formula_version,
        r_total=r_total,
        success_strict=success_strict,
        r_complete=r_complete,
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


def _compute_v1_total(
    cfg: RewardConfig,
    complete: CompleteRewardResult,
    disclosure: DisclosureRewardResult,
    escalate: EscalateRewardResult,
    efficiency: EfficiencyRewardResult,
) -> float:
    return (
        cfg.weight_complete * complete.score
        + cfg.weight_disclosure * disclosure.score
        + cfg.weight_escalate * escalate.score
        + cfg.weight_turns * efficiency.p_turns
        + cfg.weight_failed_calls * efficiency.p_failed_calls
    )


def _compute_v2_quality_ceiling_1_total(
    cfg: RewardConfig,
    task: CanonicalTask,
    complete: CompleteRewardResult,
    disclosure: DisclosureRewardResult,
    escalate: EscalateRewardResult,
    efficiency: EfficiencyRewardResult,
) -> float:
    if task.metadata.expected_terminal_action == "Escalate":
        return (
            0.60 * complete.score
            + 0.30 * disclosure.score
            + 0.10 * escalate.score
            + cfg.weight_turns * efficiency.p_turns
            + cfg.weight_failed_calls * efficiency.p_failed_calls
        )
    return (
        0.65 * complete.score
        + 0.35 * disclosure.score
        + cfg.weight_turns * efficiency.p_turns
        + cfg.weight_failed_calls * efficiency.p_failed_calls
    )


def _compute_v3_total(
    r_complete: float,
    disclosure: DisclosureRewardResult,
    efficiency: EfficiencyRewardResult,
) -> float:
    return (
        0.65 * r_complete
        + 0.35 * disclosure.score
        - 0.10 * efficiency.p_turns
        - 0.10 * efficiency.p_failed_calls
    )


def _effective_weights(cfg: RewardConfig, task: CanonicalTask) -> dict[str, float]:
    if cfg.reward_formula_version == V3_REWARD_FORMULA_VERSION:
        return {
            "R_complete": 0.65,
            "R_disclosure": 0.35,
            "R_escalate": 0.0,
            "P_turns": -0.10,
            "P_failed_calls": -0.10,
        }
    if cfg.reward_formula_version == "phase6_reward_v2_quality_ceiling_1":
        if task.metadata.expected_terminal_action == "Escalate":
            return {
                "R_complete": 0.60,
                "R_disclosure": 0.30,
                "R_escalate": 0.10,
                "P_turns": cfg.weight_turns,
                "P_failed_calls": cfg.weight_failed_calls,
            }
        return {
            "R_complete": 0.65,
            "R_disclosure": 0.35,
            "R_escalate": 0.0,
            "P_turns": cfg.weight_turns,
            "P_failed_calls": cfg.weight_failed_calls,
        }
    return {
        "R_complete": cfg.weight_complete,
        "R_disclosure": cfg.weight_disclosure,
        "R_escalate": cfg.weight_escalate,
        "P_turns": cfg.weight_turns,
        "P_failed_calls": cfg.weight_failed_calls,
    }
