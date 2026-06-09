"""Reward configuration helpers."""

from __future__ import annotations

import hashlib

from agentic_gov.verifier.nli import FROZEN_CONFIG_PATH

from .schemas import RewardConfig


def frozen_v2_bundle_sha256() -> str:
    return "sha256:" + hashlib.sha256(FROZEN_CONFIG_PATH.read_bytes()).hexdigest()


def default_reward_config() -> RewardConfig:
    return RewardConfig(nli_bundle_sha256=frozen_v2_bundle_sha256())
