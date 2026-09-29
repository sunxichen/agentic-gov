"""Phase 5 reward pipeline."""

from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.cache import CachedAdjudicator, adjudicator_request_hash
from agentic_gov.reward.complete import compute_r_complete
from agentic_gov.reward.config import default_reward_config, frozen_v2_bundle_sha256
from agentic_gov.reward.disclosure import compute_r_disclosure
from agentic_gov.reward.efficiency import compute_efficiency
from agentic_gov.reward.escalate import compute_r_escalate
from agentic_gov.reward.hard_violation import compute_hard_violation
from agentic_gov.reward.schemas import RewardBreakdown, RewardConfig, RewardV3ConfigBinding
from agentic_gov.reward.terminal import compute_r_terminal
from agentic_gov.reward.v3_config_binding import (
    build_v3_config_binding,
    validate_v3_config_binding,
)

__all__ = [
    "CachedAdjudicator",
    "RewardBreakdown",
    "RewardConfig",
    "RewardV3ConfigBinding",
    "adjudicator_request_hash",
    "build_v3_config_binding",
    "compute_efficiency",
    "compute_hard_violation",
    "compute_r_complete",
    "compute_r_disclosure",
    "compute_r_escalate",
    "compute_r_terminal",
    "compute_reward",
    "default_reward_config",
    "frozen_v2_bundle_sha256",
    "validate_v3_config_binding",
]
