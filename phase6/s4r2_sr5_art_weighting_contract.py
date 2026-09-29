"""Dev-only reference model for the SR5 heterogeneous-K ART weighting question.

This module is deliberately not imported by ``phase6.art.train_grpo``. It models
source-derived loss coefficients and emits prospective evidence only; it neither
changes ART nor authorizes K=16 runtime. The owner has not selected a group-loss
semantics: ``OWNER_DECISION_REQUIRED`` and
``PROPOSED_PENDING_OWNER_ACCEPTANCE`` remain in force.

Run deterministic evidence regeneration with::

    python -m phase6.s4r2_sr5_art_weighting_contract

The small external interface is ``compare_weighting_policies`` plus
``write_dev_evidence``. All input loss values are synthetic per-trajectory means
of ART's already-formed token policy-loss terms; this is not a trainer.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Any

STATUS_PROPOSED = "PROPOSED_PENDING_OWNER_ACCEPTANCE"
OWNER_DECISION_REQUIRED = "OWNER_DECISION_REQUIRED"
RUNTIME_BLOCKER = "BLOCKED_PENDING_ACCEPTED_ART_GROUP_LOSS_WEIGHTING_CONTRACT"
TRAJECTORY_WEIGHT_EPSILON = 1e-6
HISTORICAL_CUDA_BASE_COMMIT = "e7606bf92e109981d9793c6e592d2c261253f11e"
HISTORICAL_CUDA_FINAL_LOSS_BLOB = "935b2787be23af6e213a459b3ae509a0157bf9ca"
F1_DOCUMENTED_N_NORM = 2560.0

RETAINED = "retained"
ZERO_ADVANTAGE_REMOVED = "zero_advantage_removed"
LONG_RESULT_TOKENIZATION_REMOVED = "long_result_tokenization_removed"
ADDITIONAL_HISTORY_PARTIAL_RETENTION = "additional_history_partial_retention"
PRIMARY_RESULT = "primary"
ADDITIONAL_HISTORY_RESULT = "additional_history"
_HISTORY_ROLES = frozenset({PRIMARY_RESULT, ADDITIONAL_HISTORY_RESULT})
_REMOVAL_REASONS = frozenset({ZERO_ADVANTAGE_REMOVED, LONG_RESULT_TOKENIZATION_REMOVED})


class WeightingContractError(ValueError):
    """Raised when synthetic metadata cannot describe a finite loss objective."""


@dataclass(frozen=True, slots=True)
class SyntheticResult:
    """One primary or additional-history result before/after eligibility filtering.

    ``assistant_tokens`` contributes to its trajectory's pre-filter ``T_total``.
    ``aligned_loss_tokens`` contributes to post-filter ``M_retained`` only when
    this result is eligible. A removed long result may have no aligned mask.
    """

    assistant_tokens: int
    token_mean_loss: float
    aligned_loss_tokens: int | None = None
    eligible: bool = True
    retention_reason: str = RETAINED
    history_role: str = PRIMARY_RESULT

    @property
    def loss_tokens(self) -> int:
        return (
            self.assistant_tokens if self.aligned_loss_tokens is None else self.aligned_loss_tokens
        )


@dataclass(frozen=True, slots=True)
class SyntheticTrajectory:
    """One requested trajectory, optionally aggregated from primary/history results.

    Legacy scalar fields describe one result and remain for compact synthetic
    fixtures. ``results`` is the deeper result/history model: raw ART weight
    uses all pre-filter assistant tokens ``T_total`` while the loss uses only
    masks from eligible results ``M_retained``. For explicit results, scalar
    eligibility/reason fields are audit-neutral legacy placeholders.
    """

    assistant_tokens: int | None = None
    token_mean_loss: float | None = None
    aligned_loss_tokens: int | None = None
    eligible: bool = True
    retention_reason: str = RETAINED
    results: tuple[SyntheticResult, ...] | None = None

    @property
    def uses_result_aggregation(self) -> bool:
        return self.results is not None

    @property
    def total_assistant_tokens(self) -> int:
        if self.results is None:
            if self.assistant_tokens is None:
                raise WeightingContractError("assistant_tokens is required without results")
            return self.assistant_tokens
        return sum(result.assistant_tokens for result in self.results)

    @property
    def retained_pre_shift_assistant_tokens(self) -> int:
        if self.results is None:
            return self.total_assistant_tokens if self.eligible else 0
        return sum(result.assistant_tokens for result in self.results if result.eligible)

    @property
    def loss_tokens(self) -> int:
        if self.results is None:
            if not self.eligible:
                return 0
            return (
                self.total_assistant_tokens
                if self.aligned_loss_tokens is None
                else self.aligned_loss_tokens
            )
        return sum(result.loss_tokens for result in self.results if result.eligible)

    @property
    def is_eligible(self) -> bool:
        return self.loss_tokens > 0

    @property
    def effective_retention_reason(self) -> str:
        if self.results is None:
            return self.retention_reason
        retained = [result for result in self.results if result.eligible]
        removed = [result for result in self.results if not result.eligible]
        if retained and removed:
            return ADDITIONAL_HISTORY_PARTIAL_RETENTION
        if retained:
            return RETAINED
        return self.results[0].retention_reason

    @property
    def effective_token_mean_loss(self) -> float:
        if self.results is None:
            if not self.eligible:
                return 0.0
            if self.token_mean_loss is None:
                raise WeightingContractError("token_mean_loss is required without results")
            return self.token_mean_loss
        if not self.is_eligible:
            return 0.0
        return (
            sum(
                result.loss_tokens * result.token_mean_loss
                for result in self.results
                if result.eligible
            )
            / self.loss_tokens
        )

    @property
    def total_result_count(self) -> int:
        return 1 if self.results is None else len(self.results)

    @property
    def retained_result_count(self) -> int:
        return (
            int(self.eligible)
            if self.results is None
            else sum(result.eligible for result in self.results)
        )


@dataclass(frozen=True, slots=True)
class SyntheticGroup:
    """One requested rollout group, including retained and removed candidates.

    ``requested_k`` records the requested rollout count. When omitted, the
    candidate tuple length is used for backwards-compatible synthetic fixtures;
    evidence cases always record it explicitly. Each requested candidate has a
    boolean eligibility decision and a retention reason.
    """

    group_id: str
    trajectories: tuple[SyntheticTrajectory, ...]
    requested_k: int | None = None


@dataclass(frozen=True, slots=True)
class PolicyResult:
    """Contribution accounting for one policy over a logical submission."""

    policy: str
    group_coefficients: tuple[tuple[str, float], ...]
    group_losses: tuple[tuple[str, float], ...]
    total_loss: float
    excluded_groups: tuple[tuple[str, str], ...] = ()

    def coefficient_for(self, group_id: str) -> float:
        return dict(self.group_coefficients)[group_id]

    def loss_for(self, group_id: str) -> float:
        return dict(self.group_losses)[group_id]


def _finite(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise WeightingContractError(f"{label} must be a finite number")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise WeightingContractError(f"{label} must be finite")
    return numeric


def _positive_finite_number(value: object, label: str) -> float:
    numeric = _finite(value, label)
    if numeric <= 0:
        raise WeightingContractError(f"{label} must be a finite positive number")
    return numeric


def _positive_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise WeightingContractError(f"{label} must be a non-boolean positive integer")
    return value


def _requested_k(group: SyntheticGroup) -> int:
    return len(group.trajectories) if group.requested_k is None else group.requested_k


def _retained_rows(group: SyntheticGroup) -> tuple[tuple[int, SyntheticTrajectory], ...]:
    return tuple(
        (index, trajectory)
        for index, trajectory in enumerate(group.trajectories)
        if trajectory.is_eligible
    )


def validate_groups(groups: Sequence[SyntheticGroup]) -> tuple[SyntheticGroup, ...]:
    """Reject malformed requested/retention metadata before normalization.

    A group with candidates all removed is valid audit metadata, although no
    loss policy can use it alone. A group with no candidate records is invalid:
    its requested/retention history cannot be audited.
    """

    if not groups:
        raise WeightingContractError("at least one trajectory group is required")
    names: set[str] = set()
    validated: list[SyntheticGroup] = []
    for group in groups:
        if not isinstance(group, SyntheticGroup):
            raise WeightingContractError("each group must be a SyntheticGroup")
        if not isinstance(group.group_id, str) or not group.group_id:
            raise WeightingContractError("group_id must be a non-empty string")
        if group.group_id in names:
            raise WeightingContractError(f"duplicate group_id={group.group_id!r}")
        names.add(group.group_id)
        if not group.trajectories:
            raise WeightingContractError(f"group_id={group.group_id!r} has no requested candidates")
        requested_k = _positive_int(_requested_k(group), "requested_k")
        if requested_k != len(group.trajectories):
            raise WeightingContractError(
                "requested_k must equal the number of per-trajectory eligibility records"
            )
        for trajectory in group.trajectories:
            if not isinstance(trajectory, SyntheticTrajectory):
                raise WeightingContractError("each trajectory must be a SyntheticTrajectory")
            if trajectory.results is None:
                _positive_int(trajectory.assistant_tokens, "assistant_tokens")
                if trajectory.aligned_loss_tokens is not None:
                    _positive_int(trajectory.aligned_loss_tokens, "aligned_loss_tokens")
                _finite(trajectory.token_mean_loss, "token_mean_loss")
                if not isinstance(trajectory.eligible, bool):
                    raise WeightingContractError("eligible must be a boolean")
                if not isinstance(trajectory.retention_reason, str):
                    raise WeightingContractError("retention_reason must be a string")
                if trajectory.eligible and trajectory.retention_reason != RETAINED:
                    raise WeightingContractError(
                        "eligible trajectory must have retention_reason='retained'"
                    )
                if not trajectory.eligible and trajectory.retention_reason not in _REMOVAL_REASONS:
                    raise WeightingContractError(
                        "ineligible trajectory must have a documented removal reason"
                    )
                continue
            if not trajectory.results:
                raise WeightingContractError("results must contain a primary or history result")
            if not all(isinstance(result, SyntheticResult) for result in trajectory.results):
                raise WeightingContractError("each result must be a SyntheticResult")
            if sum(result.history_role == PRIMARY_RESULT for result in trajectory.results) != 1:
                raise WeightingContractError("results must contain exactly one primary result")
            for result in trajectory.results:
                _positive_int(result.assistant_tokens, "assistant_tokens")
                if result.aligned_loss_tokens is not None:
                    _positive_int(result.aligned_loss_tokens, "aligned_loss_tokens")
                _finite(result.token_mean_loss, "token_mean_loss")
                if not isinstance(result.eligible, bool):
                    raise WeightingContractError("result eligible must be a boolean")
                if not isinstance(result.retention_reason, str):
                    raise WeightingContractError("result retention_reason must be a string")
                if result.history_role not in _HISTORY_ROLES:
                    raise WeightingContractError(
                        "result history_role must be primary or additional_history"
                    )
                if result.eligible and result.retention_reason != RETAINED:
                    raise WeightingContractError(
                        "eligible result must have retention_reason='retained'"
                    )
                if not result.eligible and result.retention_reason not in _REMOVAL_REASONS:
                    raise WeightingContractError(
                        "ineligible result must have a documented removal reason"
                    )
        validated.append(group)
    return tuple(validated)


def _source_trajectory_coefficient(trajectory: SyntheticTrajectory) -> float:
    """Return the exact source factor ``M_retained / (T_total + 1e-6)``."""

    return trajectory.loss_tokens / (trajectory.total_assistant_tokens + TRAJECTORY_WEIGHT_EPSILON)


def source_trajectory_coefficients(
    groups: Sequence[SyntheticGroup],
) -> tuple[tuple[str, int, float], ...]:
    """Measure exact retained source coefficients before a 2x packed claim."""

    validated = validate_groups(groups)
    return tuple(
        (group.group_id, index, _source_trajectory_coefficient(trajectory))
        for group in validated
        for index, trajectory in _retained_rows(group)
    )


def assert_uniform_source_trajectory_coefficient(groups: Sequence[SyntheticGroup]) -> float:
    """Assert a sufficient, not necessary, simplification for exact K16/K8=2.

    Uniform exact per-trajectory ``M_retained/(T_total+1e-6)`` makes group
    means equal automatically. Equal group means (or the corresponding source
    sums) are the necessary condition for the actual compared groups; use
    :func:`assert_equal_group_mean_source_coefficient` for that guard.
    """

    coefficients = source_trajectory_coefficients(groups)
    if not coefficients:
        raise WeightingContractError("source coefficient requires a retained trajectory")
    reference = coefficients[0][2]
    if any(coefficient != reference for _, _, coefficient in coefficients[1:]):
        raise WeightingContractError(
            "uniform sufficient simplification requires equal M_retained/(T_total+1e-6)"
        )
    return reference


def source_group_coefficient_summaries(
    groups: Sequence[SyntheticGroup],
) -> dict[str, dict[str, float | int]]:
    """Return retained source-coefficient count, sum, and mean per actual group."""

    validated = validate_groups(groups)
    summaries: dict[str, dict[str, float | int]] = {}
    for group in validated:
        coefficients = [
            _source_trajectory_coefficient(trajectory) for _, trajectory in _retained_rows(group)
        ]
        source_sum = sum(coefficients)
        count = len(coefficients)
        summaries[group.group_id] = {
            "retained_trajectory_count": count,
            "source_coefficient_sum": source_sum,
            "source_coefficient_mean": source_sum / count if count else 0.0,
        }
    return summaries


def assert_equal_group_mean_source_coefficient(
    groups: Sequence[SyntheticGroup], *, numerator: str, denominator: str
) -> tuple[float, float]:
    """Assert the exact whole-packed group condition for the compared groups.

    For retained counts ``K_n`` and ``K_d``, K_n/K_d is the exact source-mass
    ratio iff ``sum(c_n) = (K_n/K_d) * sum(c_d)``, equivalently equal group
    means. This is necessary and sufficient; per-trajectory uniformity is only
    a convenient stronger condition.
    """

    summaries = source_group_coefficient_summaries(groups)
    try:
        numerator_summary = summaries[numerator]
        denominator_summary = summaries[denominator]
    except KeyError as error:
        raise WeightingContractError(f"unknown compared group_id={error.args[0]!r}") from error
    numerator_count = numerator_summary["retained_trajectory_count"]
    denominator_count = denominator_summary["retained_trajectory_count"]
    numerator_sum = numerator_summary["source_coefficient_sum"]
    denominator_sum = denominator_summary["source_coefficient_sum"]
    if not isinstance(numerator_count, int) or not isinstance(denominator_count, int):
        raise WeightingContractError("source coefficient count is malformed")
    if not isinstance(numerator_sum, float) or not isinstance(denominator_sum, float):
        raise WeightingContractError("source coefficient sum is malformed")
    if numerator_count <= 0 or denominator_count <= 0:
        raise WeightingContractError("whole-packed group comparison requires retained trajectories")
    if numerator_sum * denominator_count != denominator_sum * numerator_count:
        raise WeightingContractError(
            "whole-packed exact group comparison requires equal group-mean "
            "M_retained/(T_total+1e-6)"
        )
    return (
        numerator_sum / numerator_count,
        denominator_sum / denominator_count,
    )


# Compatibility names now intentionally return/assert the exact source coefficient.
aligned_loss_to_assistant_token_ratios = source_trajectory_coefficients
assert_uniform_aligned_loss_to_assistant_ratio = assert_uniform_source_trajectory_coefficient


def art_group_advantages(
    rewards: Sequence[float], *, scale_rewards: bool = True
) -> tuple[float, ...]:
    """Exactly model ART's per-``TrajectoryGroup`` reward normalization."""

    if not rewards:
        raise WeightingContractError("at least one reward is required")
    values = tuple(_finite(reward, "reward") for reward in rewards)
    mean = sum(values) / len(values)
    std = math.sqrt(sum((reward - mean) ** 2 for reward in values) / len(values))
    if not scale_rewards:
        return tuple(reward - mean for reward in values)
    return tuple((reward - mean) / (std + TRAJECTORY_WEIGHT_EPSILON) for reward in values)


def is_dropped_zero_advantage(advantage: float) -> bool:
    """Mirror ART's exact ``advantage == 0`` filter predicate."""

    return _finite(advantage, "advantage") == 0.0


def _art_raw_trajectory_weight(trajectory: SyntheticTrajectory) -> float:
    return 1.0 / (trajectory.total_assistant_tokens + TRAJECTORY_WEIGHT_EPSILON)


def _art_normalized_weights(groups: Sequence[SyntheticGroup]) -> dict[tuple[str, int], float]:
    """Model ``pack.py`` global assistant-token mean normalization for survivors."""

    validated = validate_groups(groups)
    rows = [
        (group.group_id, index, trajectory)
        for group in validated
        for index, trajectory in _retained_rows(group)
    ]
    token_count = sum(trajectory.retained_pre_shift_assistant_tokens for _, _, trajectory in rows)
    weighted_token_sum = sum(
        trajectory.retained_pre_shift_assistant_tokens * _art_raw_trajectory_weight(trajectory)
        for _, _, trajectory in rows
    )
    if token_count <= 0 or weighted_token_sum <= 0 or not math.isfinite(weighted_token_sum):
        raise WeightingContractError(
            "ART token-weight normalization requires retained trajectories"
        )
    mean_weight = weighted_token_sum / token_count
    return {
        (group_id, index): _art_raw_trajectory_weight(trajectory) / mean_weight
        for group_id, index, trajectory in rows
    }


def _result(
    policy: str,
    coefficients: dict[str, float],
    losses: dict[str, float],
    *,
    excluded_groups: tuple[tuple[str, str], ...] = (),
) -> PolicyResult:
    if not all(math.isfinite(value) and value >= 0 for value in coefficients.values()):
        raise WeightingContractError(f"{policy} produced invalid group coefficients")
    if not all(math.isfinite(value) for value in losses.values()):
        raise WeightingContractError(f"{policy} produced invalid group losses")
    return PolicyResult(
        policy=policy,
        group_coefficients=tuple((key, coefficients[key]) for key in sorted(coefficients)),
        group_losses=tuple((key, losses[key]) for key in sorted(losses)),
        total_loss=sum(losses.values()),
        excluded_groups=excluded_groups,
    )


def art_packed_batch_mean(groups: Sequence[SyntheticGroup]) -> PolicyResult:
    """Model one *whole PackedTensors* mean loss, not Unsloth execution.

    Each retained trajectory's mass is proportional to the exact source factor
    ``c_i=M_retained/(T_total+1e-6)``. For actual K16/K8 groups, exact 2x
    requires ``sum(c_k16)=2*sum(c_k8)``, equivalently equal group means; per-
    trajectory uniformity is sufficient but not necessary. Equal ``M/T`` across
    different T values remains merely approximate because of the epsilon.
    """

    validated = validate_groups(groups)
    weights = _art_normalized_weights(validated)
    total_loss_tokens = sum(
        trajectory.loss_tokens for group in validated for _, trajectory in _retained_rows(group)
    )
    if total_loss_tokens <= 0:
        raise WeightingContractError("packed denominator requires retained assistant loss tokens")
    coefficients = {group.group_id: 0.0 for group in validated}
    losses = {group.group_id: 0.0 for group in validated}
    for group in validated:
        masses = [
            weights[(group.group_id, index)] * trajectory.loss_tokens / total_loss_tokens
            for index, trajectory in _retained_rows(group)
        ]
        coefficients[group.group_id] = math.fsum(masses)
        losses[group.group_id] = math.fsum(
            mass * trajectory.effective_token_mean_loss
            for mass, (_, trajectory) in zip(masses, _retained_rows(group), strict=True)
        )
    return _result("art_packed_batch_mean", coefficients, losses)


def art_unsloth_singleton_updates(
    groups: Sequence[SyntheticGroup],
    *,
    policy_denominator_floor: float | None = None,
) -> PolicyResult:
    """Model the inspected LocalBackend/Unsloth singleton execution boundary."""

    validated = validate_groups(groups)
    if policy_denominator_floor is not None:
        policy_denominator_floor = _positive_finite_number(
            policy_denominator_floor, "policy_denominator_floor"
        )
    weights = _art_normalized_weights(validated)
    coefficients = {group.group_id: 0.0 for group in validated}
    losses = {group.group_id: 0.0 for group in validated}
    for group in validated:
        for index, trajectory in _retained_rows(group):
            loss_tokens = trajectory.loss_tokens
            denominator = float(loss_tokens)
            if policy_denominator_floor is not None:
                denominator = max(denominator, policy_denominator_floor)
            mass = weights[(group.group_id, index)] * loss_tokens / denominator
            coefficients[group.group_id] += mass
            losses[group.group_id] += mass * trajectory.effective_token_mean_loss
    suffix = "stock" if policy_denominator_floor is None else f"floor_{policy_denominator_floor:g}"
    return _result(f"art_unsloth_singleton_updates_{suffix}", coefficients, losses)


def _owner_choice_result(
    policy: str,
    groups: Sequence[SyntheticGroup],
    *,
    selected: tuple[SyntheticGroup, ...],
    denominator_for: dict[str, int],
    excluded_groups: tuple[tuple[str, str], ...] = (),
) -> PolicyResult:
    validated = validate_groups(groups)
    if not selected:
        raise WeightingContractError(f"{policy} has no trainable selected groups")
    coefficients = {group.group_id: 0.0 for group in validated}
    losses = {group.group_id: 0.0 for group in validated}
    for group in selected:
        per_trajectory_mass = 1.0 / (len(selected) * denominator_for[group.group_id])
        for _, trajectory in _retained_rows(group):
            coefficients[group.group_id] += per_trajectory_mass
            losses[group.group_id] += per_trajectory_mass * trajectory.effective_token_mean_loss
    return _result(policy, coefficients, losses, excluded_groups=excluded_groups)


def owner_choice_retained_k_equal_survivor_group(
    groups: Sequence[SyntheticGroup],
) -> PolicyResult:
    """Unaccepted semantic A: equal mass over groups with retained survivors."""

    validated = validate_groups(groups)
    selected = tuple(group for group in validated if _retained_rows(group))
    return _owner_choice_result(
        "owner_choice_A_retained_k_equal_survivor_group_UNACCEPTED",
        validated,
        selected=selected,
        denominator_for={group.group_id: len(_retained_rows(group)) for group in selected},
        excluded_groups=tuple(
            (group.group_id, "no_retained_survivors")
            for group in validated
            if not _retained_rows(group)
        ),
    )


def owner_choice_requested_k_partial_mass(groups: Sequence[SyntheticGroup]) -> PolicyResult:
    """Unaccepted semantic B: retain requested-K denominator and partial mass."""

    validated = validate_groups(groups)
    return _owner_choice_result(
        "owner_choice_B_requested_k_partial_mass_UNACCEPTED",
        validated,
        selected=validated,
        denominator_for={group.group_id: _requested_k(group) for group in validated},
    )


def owner_choice_requested_k_strict_complete(groups: Sequence[SyntheticGroup]) -> PolicyResult:
    """Unaccepted semantic C: fail closed by excluding incomplete groups."""

    validated = validate_groups(groups)
    selected = tuple(
        group for group in validated if len(_retained_rows(group)) == _requested_k(group)
    )
    return _owner_choice_result(
        "owner_choice_C_requested_k_strict_complete_fail_closed_UNACCEPTED",
        validated,
        selected=selected,
        denominator_for={group.group_id: _requested_k(group) for group in selected},
        excluded_groups=tuple(
            (group.group_id, "partial_retention_rejected_fail_closed")
            for group in validated
            if group not in selected
        ),
    )


def owner_choice_singleton_raw_weight(
    trajectory: SyntheticTrajectory,
    *,
    owner_selected_group_denominator: int,
    policy_denominator_floor: float | None = None,
) -> float:
    """Diagnostic singleton raw weight after an owner selects a semantics.

    This is not an approved patch. It uses ``D_i/(M_i*K_owner)`` so the later
    singleton factor ``weight_i * M_i / D_i`` is proportional to the selected
    per-trajectory mass. The owner must decide whether ``K_owner`` means
    retained K, requested K partial mass, or requested K strict-complete.
    """

    validate_groups((SyntheticGroup("diagnostic", (trajectory,), requested_k=1),))
    denominator_k = _positive_int(
        owner_selected_group_denominator, "owner_selected_group_denominator"
    )
    denominator = float(trajectory.loss_tokens)
    if policy_denominator_floor is not None:
        denominator = max(
            denominator,
            _positive_finite_number(policy_denominator_floor, "policy_denominator_floor"),
        )
    raw = denominator / (trajectory.loss_tokens * denominator_k)
    if not math.isfinite(raw) or raw <= 0:
        raise WeightingContractError("owner-choice singleton raw weight is non-finite")
    return raw


def group_coefficient_ratio(result: PolicyResult, *, numerator: str, denominator: str) -> float:
    """Return unsigned intended mass ratio with a finite nonzero denominator guard."""

    denominator_mass = result.coefficient_for(denominator)
    if denominator_mass <= 0:
        raise WeightingContractError("group coefficient ratio has zero denominator")
    return result.coefficient_for(numerator) / denominator_mass


def compare_weighting_policies(
    groups: Sequence[SyntheticGroup],
    *,
    documented_floor: float = F1_DOCUMENTED_N_NORM,
) -> dict[str, PolicyResult]:
    """Evaluate source behavior and all explicitly unaccepted owner choices."""

    documented_floor = _positive_finite_number(documented_floor, "documented_floor")
    validated = validate_groups(groups)
    return {
        "art_packed_batch_mean": art_packed_batch_mean(validated),
        "art_unsloth_singleton_stock": art_unsloth_singleton_updates(validated),
        "art_unsloth_singleton_documented_f1_floor": art_unsloth_singleton_updates(
            validated, policy_denominator_floor=documented_floor
        ),
        "owner_choice_A_retained_k_equal_survivor_group": (
            owner_choice_retained_k_equal_survivor_group(validated)
        ),
        "owner_choice_B_requested_k_partial_mass": owner_choice_requested_k_partial_mass(validated),
        "owner_choice_C_requested_k_strict_complete_fail_closed": (
            owner_choice_requested_k_strict_complete(validated)
        ),
    }


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _default_art_root() -> Path:
    return _repo_root().parent / "ART"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _git(art_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(art_root), *args], check=True, capture_output=True, text=True
    )
    return completed.stdout.strip()


def inspect_local_art_source(art_root: Path | None = None) -> dict[str, Any]:
    """Capture accessible local reference source and historical CUDA lineage."""

    root = art_root or _default_art_root()
    if not (root / ".git").exists():
        raise WeightingContractError(f"local ART reference checkout is unavailable: {root}")
    source_files = (
        "src/art/preprocessing/tokenize.py",
        "src/art/preprocessing/pack.py",
        "src/art/loss.py",
        "src/art/local/backend.py",
        "src/art/preprocessing/inputs.py",
        "src/art/unsloth/train.py",
    )
    source_hashes = {relative: _sha256(root / relative) for relative in source_files}
    base_objects = {
        relative: _git(root, "rev-parse", f"{HISTORICAL_CUDA_BASE_COMMIT}:{relative}")
        for relative in source_files
    }
    comparison = subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "diff",
            "--quiet",
            f"{HISTORICAL_CUDA_BASE_COMMIT}..HEAD",
            "--",
            *source_files,
        ],
        check=False,
    ).returncode
    if comparison not in {0, 1}:
        raise WeightingContractError("could not compare local ART source to historical CUDA base")
    repo_root = _repo_root()
    patch_paths = (
        repo_root / "patches/art/phase6-cispo-drift-telemetry.patch",
        repo_root / "patches/art/phase6-tier0-grad-guard.patch",
        repo_root / "patches/art/phase6-s3r2-loss-norm-floor.patch",
    )
    art_spec = importlib.util.find_spec("art")
    try:
        installed_distribution = importlib.metadata.version("openpipe-art")
    except importlib.metadata.PackageNotFoundError:
        installed_distribution = None
    dev_importable = art_spec is not None
    dev_distribution_installed = installed_distribution is not None
    return {
        "status": STATUS_PROPOSED,
        "owner_decision_status": OWNER_DECISION_REQUIRED,
        "lineage_verification_status": "LIMITED_HISTORICAL_CUDA_LINEAGE_AND_LOCAL_REFERENCE_ONLY",
        "limitation": (
            "The agentic-gov development venv has no importable art package and the CUDA "
            "checkout is not mounted here. Historical CUDA records, not this host, establish "
            "the executed patched checkout."
            if not dev_importable and not dev_distribution_installed
            else "The development host ART import/distribution state below is observed locally, "
            "but the CUDA checkout is not mounted here. Historical CUDA records, not this host, "
            "establish the executed patched checkout."
        ),
        "development_host": {
            "project_art_importable": dev_importable,
            "project_art_distribution_installed": dev_distribution_installed,
            "openpipe_art_distribution_version": installed_distribution,
        },
        "local_reference_checkout": {
            "path_relative_to_repo": str(root.relative_to(repo_root.parent)),
            "remote_origin": _git(root, "remote", "get-url", "origin"),
            "head": _git(root, "rev-parse", "HEAD"),
            "branch": _git(root, "branch", "--show-current"),
            "dirty": bool(_git(root, "status", "--porcelain=v1")),
            "package": "openpipe-art==0.5.18",
            "sha256": source_hashes,
            "historical_base_relevant_files_identical_to_local_head": comparison == 0,
        },
        "historical_cuda_execution": {
            "checkout_path": "/root/autodl-tmp/src/OpenPipe-ART-main",
            "base_commit": HISTORICAL_CUDA_BASE_COMMIT,
            "package": "openpipe-art==0.5.18",
            "base_git_objects": base_objects,
            "recorded_dirty_state": ["src/art/loss.py", "src/art/unsloth/train.py"],
            "recorded_final_loss_git_blob": HISTORICAL_CUDA_FINAL_LOSS_BLOB,
            "recorded_f1_environment": {
                "PHASE6_LOSS_NORM_FLOOR": "1",
                "PHASE6_LOSS_NORM_N": "2560",
            },
            "evidence_paths": [
                "phase6/artifacts/s3r2_cuda_evidence/t4r2/preflight/art_baseline_verification.txt",
                "phase6/artifacts/s3r2_cuda_evidence/t4r2/preflight/minloop_env_verified.txt",
                "phase6/artifacts/s3r2_cuda_evidence/t4r2/preflight/art_patch_symbols.txt",
            ],
            "patches": {str(path.relative_to(repo_root)): _sha256(path) for path in patch_paths},
        },
        "source_locations": {
            "reward_advantage": "src/art/preprocessing/tokenize.py:264-300",
            "token_weight_normalization": "src/art/preprocessing/pack.py:161-188",
            "mean_reduction": "src/art/loss.py:46-52,205-211",
            "local_backend_no_result_packing": "src/art/local/backend.py:192-194,592-600",
            "singleton_train_input": "src/art/preprocessing/inputs.py:17-43",
            "unsloth_sequence_loop": "src/art/unsloth/train.py:830-844",
        },
    }


def _synthetic_groups(
    *, unequal_lengths: bool, differing_losses: bool, aligned_ratio: float = 1.0
) -> tuple[SyntheticGroup, ...]:
    k8_lengths = (10_000,) * 8 if unequal_lengths else (100,) * 8
    k16_lengths = (10,) * 16 if unequal_lengths else (100,) * 16
    k8_losses = (
        tuple(0.2 + 0.1 * (index % 4) for index in range(8)) if differing_losses else (1.0,) * 8
    )
    k16_losses = (
        tuple(0.5 + 0.05 * (index % 5) for index in range(16)) if differing_losses else (1.0,) * 16
    )
    return (
        SyntheticGroup(
            "k8",
            tuple(
                SyntheticTrajectory(length, loss, int(length * aligned_ratio))
                for length, loss in zip(k8_lengths, k8_losses, strict=True)
            ),
            requested_k=8,
        ),
        SyntheticGroup(
            "k16",
            tuple(
                SyntheticTrajectory(length, loss, int(length * aligned_ratio))
                for length, loss in zip(k16_lengths, k16_losses, strict=True)
            ),
            requested_k=16,
        ),
    )


def _mismatched_mask_groups() -> tuple[SyntheticGroup, ...]:
    return (
        SyntheticGroup("k8", tuple(SyntheticTrajectory(100, 1.0, 50) for _ in range(8)), 8),
        SyntheticGroup("k16", tuple(SyntheticTrajectory(100, 1.0, 100) for _ in range(16)), 16),
    )


def _heterogeneous_equal_group_mean_groups() -> tuple[SyntheticGroup, ...]:
    """Use two c values per group while preserving equal c group means exactly."""

    low = SyntheticTrajectory(1, 1.0, 1)
    high = SyntheticTrajectory(2, 1.0, 1)
    return (
        SyntheticGroup("k8", (low,) * 4 + (high,) * 4, 8),
        SyntheticGroup("k16", (low,) * 8 + (high,) * 8, 16),
    )


def _partial_retained_equal_group_mean_groups() -> tuple[SyntheticGroup, ...]:
    """Retain 14 K16 trajectories and 8 K8 trajectories with equal c means."""

    removed = (
        SyntheticTrajectory(100, 1.0, eligible=False, retention_reason=ZERO_ADVANTAGE_REMOVED),
        SyntheticTrajectory(
            100, 1.0, eligible=False, retention_reason=LONG_RESULT_TOKENIZATION_REMOVED
        ),
    )
    return (
        SyntheticGroup("k8", tuple(SyntheticTrajectory(100, 1.0) for _ in range(8)), 8),
        SyntheticGroup("k16", (*(SyntheticTrajectory(100, 1.0) for _ in range(14)), *removed), 16),
    )


def _partial_retention_groups() -> tuple[SyntheticGroup, ...]:
    """Return a partial K16 case including one mixed primary/additional trajectory."""

    removed = (
        SyntheticTrajectory(100, 1.0, eligible=False, retention_reason=ZERO_ADVANTAGE_REMOVED),
        SyntheticTrajectory(
            100, 1.0, eligible=False, retention_reason=LONG_RESULT_TOKENIZATION_REMOVED
        ),
    )
    mixed_primary_and_dropped_additional = SyntheticTrajectory(
        results=(
            SyntheticResult(100, 0.2, 100, eligible=True, retention_reason=RETAINED),
            SyntheticResult(
                9_000,
                1.0,
                None,
                eligible=False,
                retention_reason=LONG_RESULT_TOKENIZATION_REMOVED,
                history_role=ADDITIONAL_HISTORY_RESULT,
            ),
        )
    )
    return (
        SyntheticGroup("k8", tuple(SyntheticTrajectory(100, 1.0) for _ in range(8)), 8),
        SyntheticGroup(
            "k16",
            (
                *(SyntheticTrajectory(100, 1.0) for _ in range(13)),
                mixed_primary_and_dropped_additional,
                *removed,
            ),
            16,
        ),
    )


def _result_dict(result: PolicyResult) -> dict[str, Any]:
    coefficients = dict(result.group_coefficients)
    return {
        "policy": result.policy,
        "group_coefficients": coefficients,
        "group_losses": dict(result.group_losses),
        "total_loss": result.total_loss,
        "excluded_groups": dict(result.excluded_groups),
        "k16_to_k8_coefficient_ratio": group_coefficient_ratio(
            result, numerator="k16", denominator="k8"
        ),
    }


def _retention_summary(groups: Sequence[SyntheticGroup]) -> list[dict[str, Any]]:
    return [
        {
            "group_id": group.group_id,
            "requested_k": _requested_k(group),
            "retained_k": len(_retained_rows(group)),
            "is_complete": len(_retained_rows(group)) == _requested_k(group),
            "trajectories": [
                {
                    "eligible": trajectory.is_eligible,
                    "retention_reason": trajectory.effective_retention_reason,
                    "total_result_count": trajectory.total_result_count,
                    "retained_result_count": trajectory.retained_result_count,
                    "pre_filter_assistant_tokens_total": trajectory.total_assistant_tokens,
                    "retained_aligned_loss_tokens_total": trajectory.loss_tokens,
                    "exact_source_coefficient": _source_trajectory_coefficient(trajectory)
                    if trajectory.is_eligible
                    else 0.0,
                    "retained_token_mean_loss": trajectory.effective_token_mean_loss,
                    "results": [
                        {
                            "history_role": result.history_role,
                            "assistant_tokens": result.assistant_tokens,
                            "aligned_loss_tokens": result.loss_tokens if result.eligible else None,
                            "eligible": result.eligible,
                            "retention_reason": result.retention_reason,
                            "token_mean_loss": result.token_mean_loss,
                        }
                        for result in trajectory.results
                    ]
                    if trajectory.results is not None
                    else [],
                }
                for trajectory in group.trajectories
            ],
        }
        for group in groups
    ]


def _trajectory_retention_quality_effects(groups: Sequence[SyntheticGroup]) -> list[dict[str, Any]]:
    """Expose source-mass dilution caused by retained/dropped history mixtures."""

    effects: list[dict[str, Any]] = []
    for group in groups:
        retained = [trajectory for _, trajectory in _retained_rows(group)]
        mixed = [
            trajectory
            for trajectory in retained
            if trajectory.effective_retention_reason == ADDITIONAL_HISTORY_PARTIAL_RETENTION
        ]
        complete = [trajectory for trajectory in retained if trajectory.total_result_count == 1]
        effects.append(
            {
                "group_id": group.group_id,
                "retained_trajectory_count": len(retained),
                "retained_source_coefficient_sum": sum(
                    _source_trajectory_coefficient(trajectory) for trajectory in retained
                ),
                "mixed_result_trajectory_count": len(mixed),
                "mixed_trajectory_source_coefficients": [
                    _source_trajectory_coefficient(trajectory) for trajectory in mixed
                ],
                "complete_single_result_source_coefficient": (
                    _source_trajectory_coefficient(complete[0]) if complete else None
                ),
                "mixed_to_complete_source_coefficient_ratio": (
                    _source_trajectory_coefficient(mixed[0])
                    / _source_trajectory_coefficient(complete[0])
                    if mixed and complete
                    else None
                ),
            }
        )
    return effects


def _packed_two_x_claim(groups: Sequence[SyntheticGroup]) -> dict[str, Any]:
    summaries = source_group_coefficient_summaries(groups)
    try:
        k16_summary = summaries["k16"]
        k8_summary = summaries["k8"]
        k16_count = k16_summary["retained_trajectory_count"]
        k8_count = k8_summary["retained_trajectory_count"]
    except KeyError as error:
        return {
            "exact_group_mean_condition_satisfied": False,
            "exact_two_x_condition_satisfied": False,
            "reason": f"unknown compared group_id={error.args[0]!r}",
            "quantitative_claim": "K16/K8=2 is inapplicable without both compared groups",
        }
    if not isinstance(k16_count, int) or not isinstance(k8_count, int) or k8_count <= 0:
        raise WeightingContractError("packed claim retained counts are malformed")
    retained_count_ratio = k16_count / k8_count
    try:
        k16_mean, k8_mean = assert_equal_group_mean_source_coefficient(
            groups, numerator="k16", denominator="k8"
        )
    except WeightingContractError as error:
        return {
            "exact_group_mean_condition_satisfied": False,
            "exact_two_x_condition_satisfied": False,
            "k16_retained_count": k16_count,
            "k8_retained_count": k8_count,
            "retained_count_ratio_when_equal_means": retained_count_ratio,
            "reason": str(error),
            "quantitative_claim": "2x is inapplicable because actual group source means differ",
        }
    try:
        uniform_coefficient = assert_uniform_source_trajectory_coefficient(groups)
    except WeightingContractError:
        uniform_coefficient = None
    exact_two_x = (k16_count, k8_count) == (16, 8)
    claim: dict[str, Any] = {
        "exact_group_mean_condition_satisfied": True,
        "exact_two_x_condition_satisfied": exact_two_x,
        "k16_retained_count": k16_count,
        "k8_retained_count": k8_count,
        "retained_count_ratio_when_equal_means": retained_count_ratio,
        "k16_source_coefficient_mean": k16_mean,
        "k8_source_coefficient_mean": k8_mean,
        "uniform_per_trajectory_coefficient_sufficient_simplification": uniform_coefficient
        is not None,
        "uniform_exact_source_coefficient": uniform_coefficient,
    }
    if exact_two_x:
        claim["quantitative_claim"] = (
            "K16/K8=2 exactly: retained counts are 16/8 and group means are equal"
        )
    else:
        claim["quantitative_claim"] = (
            "2x is inapplicable: equal group means imply the actual retained-count ratio, not 2"
        )
    return claim


def _case_payload(case: str, groups: tuple[SyntheticGroup, ...]) -> dict[str, Any]:
    return {
        "case": case,
        "k8_pre_filter_assistant_tokens": [
            trajectory.total_assistant_tokens for trajectory in groups[0].trajectories
        ],
        "k16_pre_filter_assistant_tokens": [
            trajectory.total_assistant_tokens for trajectory in groups[1].trajectories
        ],
        "k8_retained_aligned_loss_tokens": [
            trajectory.loss_tokens for trajectory in groups[0].trajectories
        ],
        "k16_retained_aligned_loss_tokens": [
            trajectory.loss_tokens for trajectory in groups[1].trajectories
        ],
        "exact_source_coefficients": [
            {"group_id": group_id, "trajectory_index": index, "coefficient": coefficient}
            for group_id, index, coefficient in source_trajectory_coefficients(groups)
        ],
        "source_group_coefficient_summaries": source_group_coefficient_summaries(groups),
        "whole_packed_two_x_claim": _packed_two_x_claim(groups),
        "retention": _retention_summary(groups),
        "trajectory_retention_quality_effects": _trajectory_retention_quality_effects(groups),
        "results": {
            name: _result_dict(result)
            for name, result in compare_weighting_policies(groups).items()
        },
    }


def build_synthetic_comparison() -> dict[str, Any]:
    """Produce deterministic K8/K16 evidence for masks and retention semantics."""

    cases: list[dict[str, Any]] = []
    for unequal_lengths in (False, True):
        for differing_losses in (False, True):
            cases.append(
                _case_payload(
                    ("unequal" if unequal_lengths else "equal")
                    + "_assistant_lengths_"
                    + ("differing" if differing_losses else "equal")
                    + "_trajectory_losses",
                    _synthetic_groups(
                        unequal_lengths=unequal_lengths, differing_losses=differing_losses
                    ),
                )
            )
    cases.extend(
        (
            _case_payload(
                "unequal_assistant_lengths_equal_half_aligned_loss_ratios",
                _synthetic_groups(unequal_lengths=True, differing_losses=False, aligned_ratio=0.5),
            ),
            _case_payload("mismatched_aligned_loss_to_assistant_ratios", _mismatched_mask_groups()),
            _case_payload(
                "heterogeneous_source_coefficients_equal_group_means",
                _heterogeneous_equal_group_mean_groups(),
            ),
            _case_payload(
                "partial_retained_k14_equal_group_means",
                _partial_retained_equal_group_mean_groups(),
            ),
            _case_payload(
                "partial_retention_zero_advantage_long_result_and_additional_history",
                _partial_retention_groups(),
            ),
        )
    )
    return {
        "status": STATUS_PROPOSED,
        "owner_decision_status": OWNER_DECISION_REQUIRED,
        "scope": "deterministic synthetic reference only; no ART runtime execution",
        "documented_f1_policy_floor": F1_DOCUMENTED_N_NORM,
        "cases": cases,
    }


def build_proposed_contract() -> dict[str, Any]:
    """Return owner-unaccepted contract alternatives and source constraints."""

    return {
        "schema_version": 5,
        "status": STATUS_PROPOSED,
        "owner_decision_status": OWNER_DECISION_REQUIRED,
        "runtime_status": RUNTIME_BLOCKER,
        "scope": "SR5 Dev-only loss-weighting reference; no ART patch, CUDA, rollout, or training",
        "non_decision": (
            "No group-loss objective is accepted or recommended. The owner must select one "
            "semantic below, define retention handling, and accept a contract before runtime work."
        ),
        "whole_packed_counterfactual_condition": {
            "trajectory_equation": "c_i = M_retained_i / (T_total_i + 1e-6)",
            "actual_group_condition": (
                "Exact K16/K8=2 requires actual retained counts 16/8 and "
                "sum(c_k16)=2*sum(c_k8), equivalently mean(c_k16)=mean(c_k8)."
            ),
            "partial_retention_rule": (
                "When group means are equal but retained counts differ, exact source mass ratio is "
                "retained_k16/retained_k8; 2x is inapplicable rather than implied by requested K."
            ),
            "uniform_sufficient_simplification": (
                "Uniform c_i across all retained trajectories is sufficient but not necessary; "
                "heterogeneous within-group c_i can have equal group means."
            ),
            "approximation_note": (
                "Equal M/T across unequal T is insufficient: (10000,5000) and (10,5) "
                "produce an approximate, not exact, 2x ratio because of +1e-6."
            ),
            "required_before_quantitative_use": (
                "An accepted implementation must measure source sums/means for the actual compared "
                "groups and assert sum(c_k16)=2*sum(c_k8), or the equivalent equal-group-mean condition."
            ),
        },
        "owner_choice_semantics": {
            "A_retained_k_equal_survivor_group": {
                "status": "UNACCEPTED_OWNER_CHOICE",
                "equation": "(1/G_survivor) * sum_g[(1/K_retained_g) * sum_retained_i loss_i]",
                "retention_behavior": "groups with survivors are renormalized; zero-survivor groups are excluded",
            },
            "B_requested_k_partial_mass": {
                "status": "UNACCEPTED_OWNER_CHOICE",
                "equation": "(1/G_requested) * sum_g[(1/K_requested_g) * sum_retained_i loss_i]",
                "retention_behavior": "partial group mass is retained_k/requested_k of a complete group's mass",
            },
            "C_requested_k_strict_complete_fail_closed": {
                "status": "UNACCEPTED_OWNER_CHOICE",
                "equation": "(1/G_complete) * sum_complete_g[(1/K_requested_g) * sum_i loss_i]",
                "retention_behavior": "a partial group is excluded/rejected; complete groups have equal mass",
            },
        },
        "decision_matrix": [
            {
                "semantic": "A retained-K equal-survivor-group",
                "estimator_meaning": "equal mean over groups that still have one or more retained trajectories",
                "selection_retention_bias": "renormalizes observed survivors; conditioning on retention can bias group representation",
                "cost": "lowest data discard, but requires retention audit and survivor-group normalization",
                "group_mass": "1/G_survivor for every surviving group; zero for no-survivor groups",
                "homogeneous_k8_compatibility": "only if all K8 groups are complete or owner accepts survivor conditioning",
            },
            {
                "semantic": "B requested-K partial-mass",
                "estimator_meaning": "requested-group mean with missing trajectories contributing zero mass",
                "selection_retention_bias": "does not renormalize partial groups, but missingness still changes the estimand",
                "cost": "keeps partial data and needs requested-K plus reason audit",
                "group_mass": "retained_k/requested_k of a complete group's mass",
                "homogeneous_k8_compatibility": "yes for complete homogeneous K8; partial K8 changes mass",
            },
            {
                "semantic": "C requested-K strict-complete/fail-closed",
                "estimator_meaning": "equal mean over only complete requested groups",
                "selection_retention_bias": "avoids within-group partial mass but selection occurs at complete-group exclusion",
                "cost": "highest discard/retry burden; partial groups are rejected",
                "group_mass": "1/G_complete for each complete group; zero for rejected partial groups",
                "homogeneous_k8_compatibility": "yes for complete homogeneous K8; incomplete K8 is fail-closed",
            },
        ],
        "why_not_current_art": {
            "packed_tensor_algebra": (
                "whole-PackedTensors mass is proportional to c_i=M_retained_i/(T_total_i+1e-6); "
                "K16/K8=2 is exact only with actual retained counts 16/8 plus "
                "sum(c_k16)=2*sum(c_k8); equal means otherwise imply the retained-count ratio"
            ),
            "executed_unsloth_algebra": (
                "LocalBackend disables result packing and submits singleton sequences, making stock "
                "group mass length- and M_i-sensitive; the optional F1 policy floor changes it again"
            ),
            "conclusion": "current ART supplies none of the owner-unaccepted heterogeneous-K objectives",
        },
        "required_acceptance_invariants": [
            "record requested_k plus trajectory and result/history eligibility/retention reasons before reduction",
            "define zero-advantage, long-result/tokenization, and mixed additional-history partial retention handling",
            "measure actual retained counts and source sums/means; assert 16/8 plus sum(c_k16)=2*sum(c_k8) before using exact 2x",
            "define group mass and reduction scope for the owner-selected semantic",
            "all-homogeneous-K8 runtime remains byte-for-byte/numerically stock unless separately accepted",
            "no group is split across a reduction scope without compensating aggregation",
        ],
        "smallest_safe_seam_assessment": {
            "repo_side_group_metadata_only": "insufficient: ART TrajectoryGroup metadata is not read by tokenize/pack/loss",
            "preprocessing_weight_multiplier_only": "insufficient for current singleton Unsloth execution",
            "packed_loss_only": "insufficient unless actual optimizer loss consumes all relevant sequences together",
            "separate_homogeneous_updates": "not equivalent: optimizer-step count/order and Adam state change",
            "prospective_seam_if_owner_accepts": (
                "ART LocalBackend/Unsloth train-input plus loss-reduction seam: retain requested and "
                "eligibility metadata through post-tokenization filtering, then reduce one atomic logical submission"
            ),
        },
        "implementation_note_if_owner_accepts": {
            "singleton_raw_weight_equation": (
                "after the owner selects a group denominator K_owner, diagnostic raw_weight_i is "
                "proportional to D_i/(M_i*K_owner)"
            ),
            "caveat": "an atomic gradient reduction remains required; sequential optimizer updates are not the batch objective",
            "mask_measurement_requirement": "measure/assert actual retained counts and source sums or equal group means before applying an exact whole-packed 2x argument",
        },
        "additional_history_limit": (
            "This reference now records primary/additional result counts, all pre-filter T_total tokens, "
            "and retained M_total tokens. Its synthetic trajectory mean is M-weighted over retained results. "
            "A future accepted implementation must still verify ART's actual per-history loss aggregation and "
            "optimizer reduction scope; this prototype does not claim those runtime semantics are quantified."
        ),
    }


def _analysis_markdown(lineage: dict[str, Any], comparison: dict[str, Any]) -> str:
    cases = {case["case"]: case for case in comparison["cases"]}
    equal = cases["equal_assistant_lengths_equal_trajectory_losses"]["results"]
    unequal = cases["unequal_assistant_lengths_equal_trajectory_losses"]["results"]
    equal_ratio = cases["unequal_assistant_lengths_equal_half_aligned_loss_ratios"]["results"]
    mismatch = cases["mismatched_aligned_loss_to_assistant_ratios"]["results"]
    heterogeneous_case = cases["heterogeneous_source_coefficients_equal_group_means"]
    heterogeneous = heterogeneous_case["results"]
    partial_count_case = cases["partial_retained_k14_equal_group_means"]
    partial_count = partial_count_case["results"]
    partial_case = cases["partial_retention_zero_advantage_long_result_and_additional_history"]
    partial = partial_case["results"]
    history_effect = partial_case["trajectory_retention_quality_effects"][1]
    return f"""# SR5 ART heterogeneous-K weighting — Dev reference analysis

**Status:** `{STATUS_PROPOSED}`

**Owner decision:** `{OWNER_DECISION_REQUIRED}`

**Runtime:** `{RUNTIME_BLOCKER}`

This is a reference prototype, not trainer code. It is not imported by
`phase6/art/train_grpo.py`, does not modify ART, and does not authorize SR5 K=16.
No owner-choice semantic below is accepted or recommended.

## Source-derived whole-packed condition

ART tokenization assigns raw `1/(T_total_i + 1e-6)`, where `T_total_i` includes
pre-filter primary **and all additional-history** assistant tokens. The policy
loss uses only post-filter retained aligned masks `M_retained_i`. Therefore a
whole `PackedTensors` trajectory mass is proportional to the exact source
coefficient `M_retained_i/(T_total_i+1e-6)`, not `M_i/T_i`.

For actual retained K16/K8 groups, exact K16/K8=2 requires actual retained
counts 16/8 **and** `sum(c_k16)=2*sum(c_k8)`, equivalently equal mean `c`.
If group means are equal but retained counts are 14/8, exact source mass is
14/8=1.75: 2x is inapplicable and must not be inferred from requested K.
Uniform retained per-trajectory `c_i` is a convenient **sufficient
simplification**, not a necessary condition. Equal `M/T` is also not enough
when T differs: `(T,M)=(10000,5000)` and `(10,5)` have equal 0.5 ratios but
unequal exact source coefficients because of `+1e-6`; their 2x result is
**approximate**. An accepted implementation must measure actual group source
sums/means and assert the relevant source-sum relation before an exact 2x claim.

| Whole-packed synthetic case | Actual group source-sum condition | Actual unrounded K16 / K8 mass |
|---|---|---:|
| Equal lengths, `M=T` | equal group means; uniform c is sufficient | {equal["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"]!r} |
| Unequal lengths (K8=10000, K16=10), `M=T` | not satisfied; **approximate** 2x | {unequal["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"]!r} |
| Unequal lengths, both `M/T=0.5` | not satisfied; **approximate** 2x | {equal_ratio["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"]!r} |
| Equal lengths, K8 `M/T=0.5`, K16 `M/T=1` | not satisfied | {mismatch["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"]!r} |
| Heterogeneous c within each group, equal means | retained counts 16/8 satisfied; uniform c is false | {heterogeneous["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"]!r} |
| Partial K16: retained counts 14/8, equal means | 2x inapplicable; exact ratio is 14/8 | {partial_count["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"]!r} |

The heterogeneous case intentionally uses two different c values per group but
repeats their composition at K8 and K16. Its JSON records the source sums and
means used by the actual-group guard; it demonstrates that uniform c is not a
necessary condition for exact 2x. The 14/8 case separately proves that equal
means alone do not authorize a 2x statement without the actual retained 16/8 counts.

The inspected LocalBackend disables result packing and current Unsloth sends
singletons. Its stock coefficient is proportional to `w'_i * M_i/D_i`; the
optional F1 floor changes `D_i`. Thus current execution does not itself provide
any of the owner-choice objectives below.

## Owner decision required: three unaccepted semantics

The partial-retention synthetic case records K8=8/8 retained trajectories and
K16=14/16 retained trajectories. Two K16 trajectories are wholly removed for
`zero_advantage_removed` and `long_result_tokenization_removed`. A third K16
trajectory remains eligible: its primary result is retained while one long
additional-history result is dropped. It records
`additional_history_partial_retention`, total/retained result counts 2/1,
`T_total=9100`, and `M_retained=100`; it is **not** modeled as a removed
trajectory.

That retained mixed trajectory's exact source coefficient is
`{history_effect["mixed_trajectory_source_coefficients"][0]!r}`, versus the
complete one-result coefficient
`{history_effect["complete_single_result_source_coefficient"]!r}`. Its source
mass is `{history_effect["mixed_to_complete_source_coefficient_ratio"]!r}` of
that complete trajectory's mass. This is the recorded quality/mass effect of
retaining a primary result while a long additional history is filtered.

| Unaccepted semantic | Estimator meaning | Selection / retention bias | Cost | Group mass | Homogeneous-K8 compatibility |
|---|---|---|---|---|---|
| A retained-K equal-survivor-group | Equal mean over groups with survivors | Renormalizes survivors; conditional on retention | Lowest discard; audit survivors | Every survivor group `1/G_survivor` | Only when complete, or owner accepts conditioning |
| B requested-K partial-mass | Requested-group mean; missing paths carry no mass | No survivor renormalization, but missingness changes estimand | Keeps partial data; audit requested K/reasons | `retained_k/requested_k` of complete mass | Complete K8 yes; partial K8 changes mass |
| C requested-K strict-complete/fail-closed | Equal mean over complete requested groups | Complete-group exclusion selects data | Highest discard/retry burden | Complete groups `1/G_complete`; partial=0 | Complete K8 yes; incomplete K8 rejected |

Synthetic partial-case owner-choice K16/K8 mass ratios are A=
{partial["owner_choice_A_retained_k_equal_survivor_group"]["k16_to_k8_coefficient_ratio"]!r},
B={partial["owner_choice_B_requested_k_partial_mass"]["k16_to_k8_coefficient_ratio"]!r},
and C={partial["owner_choice_C_requested_k_strict_complete_fail_closed"]["k16_to_k8_coefficient_ratio"]!r}
(the C result records K16 as `partial_retention_rejected_fail_closed`). Current
whole-packed ART source mass for this same mixed-history case is
`{partial["art_packed_batch_mean"]["k16_to_k8_coefficient_ratio"]!r}`, which
shows the source-coefficient quality effect is distinct from each owner-choice
estimator. These are comparisons for owner review, not an accepted objective.

## Boundaries preserved

- Runtime remains `{RUNTIME_BLOCKER}`.
- No ART patch, `train_grpo` integration, provider/CUDA/probe/training/SFT, or
  final-holdout action occurred.
- An accepted implementation would still need an atomic reduction scope; extra
  sequential optimizer updates are not equivalent to a batch objective.
- Synthetic history means are M-weighted over retained results. Actual ART per-history loss aggregation and optimizer reduction remain explicit owner-acceptance items; this prototype does not claim they are runtime-quantified.

## Provenance and limitation

Local reference: `{lineage["local_reference_checkout"]["path_relative_to_repo"]}` at
`{lineage["local_reference_checkout"]["head"]}`, clean={not lineage["local_reference_checkout"]["dirty"]}.
Its relevant base files are identical to historical CUDA base
`{HISTORICAL_CUDA_BASE_COMMIT}`. Historical CUDA evidence records openpipe-art
0.5.18, F1 enabled at N=2560, and final loss blob
`{HISTORICAL_CUDA_FINAL_LOSS_BLOB}`.

**Limitation:** {lineage["limitation"]} No CUDA checkout/import was executed here.
"""


def write_dev_evidence(output_dir: Path, *, art_root: Path | None = None) -> dict[str, Path]:
    """Write the complete deterministic prospective evidence set."""

    lineage = inspect_local_art_source(art_root)
    contract = build_proposed_contract()
    comparison = build_synthetic_comparison()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "contract": output_dir / "proposed_contract.json",
        "analysis": output_dir / "analysis.md",
        "lineage": output_dir / "art_source_lineage.json",
        "comparison": output_dir / "synthetic_comparison.json",
        "readme": output_dir / "README.md",
    }
    paths["contract"].write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths["lineage"].write_text(
        json.dumps(lineage, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths["comparison"].write_text(
        json.dumps(comparison, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    paths["analysis"].write_text(_analysis_markdown(lineage, comparison), encoding="utf-8")
    paths["readme"].write_text(
        f"# SR5 ART weighting Dev evidence\n\n**Status:** `{STATUS_PROPOSED}`\n\n"
        f"**Owner decision:** `{OWNER_DECISION_REQUIRED}`\n\n"
        "Regenerate deterministically with:\n\n```bash\n"
        "python -m phase6.s4r2_sr5_art_weighting_contract "
        "--output-dir phase6/artifacts/s4r2_sr5_art_weighting_dev_evidence\n```\n\n"
        f"K16 runtime remains `{RUNTIME_BLOCKER}`. This directory is prospective Dev evidence "
        "only; it does not modify ART or authorize training.\n",
        encoding="utf-8",
    )
    return paths


def _cli() -> int:
    parser = argparse.ArgumentParser(description="Regenerate SR5 ART weighting Dev evidence")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("phase6/artifacts/s4r2_sr5_art_weighting_dev_evidence"),
    )
    parser.add_argument("--art-root", type=Path, default=None)
    args = parser.parse_args()
    paths = write_dev_evidence(args.output_dir, art_root=args.art_root)
    print(json.dumps({name: str(path) for name, path in paths.items()}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())


__all__ = [
    "ADDITIONAL_HISTORY_PARTIAL_RETENTION",
    "ADDITIONAL_HISTORY_RESULT",
    "F1_DOCUMENTED_N_NORM",
    "LONG_RESULT_TOKENIZATION_REMOVED",
    "OWNER_DECISION_REQUIRED",
    "PRIMARY_RESULT",
    "RETAINED",
    "RUNTIME_BLOCKER",
    "STATUS_PROPOSED",
    "ZERO_ADVANTAGE_REMOVED",
    "SyntheticGroup",
    "SyntheticResult",
    "SyntheticTrajectory",
    "WeightingContractError",
    "aligned_loss_to_assistant_token_ratios",
    "art_group_advantages",
    "art_packed_batch_mean",
    "art_unsloth_singleton_updates",
    "assert_equal_group_mean_source_coefficient",
    "assert_uniform_aligned_loss_to_assistant_ratio",
    "assert_uniform_source_trajectory_coefficient",
    "build_proposed_contract",
    "build_synthetic_comparison",
    "compare_weighting_policies",
    "group_coefficient_ratio",
    "inspect_local_art_source",
    "is_dropped_zero_advantage",
    "owner_choice_requested_k_partial_mass",
    "owner_choice_requested_k_strict_complete",
    "owner_choice_retained_k_equal_survivor_group",
    "owner_choice_singleton_raw_weight",
    "source_group_coefficient_summaries",
    "source_trajectory_coefficients",
    "validate_groups",
    "write_dev_evidence",
]
