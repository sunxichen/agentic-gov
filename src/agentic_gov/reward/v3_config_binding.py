"""Canonical config identity helpers for prospective Reward v3 inputs."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from agentic_gov.verifier.nli import ThresholdBundle, load_frozen_bundle

from .config import frozen_v2_bundle_sha256
from .schemas import RewardConfig, RewardV3ConfigBinding
from .terminal import TERMINAL_ACTIONS

V3_REWARD_FORMULA_VERSION = "phase6_reward_v3_terminal_gated_outcome"
_V3_WEIGHTS = {
    "R_complete": 0.65,
    "R_disclosure": 0.35,
    "R_escalate": 0.0,
    "P_turns": -0.10,
    "P_failed_calls": -0.10,
}


def materialize_v3_effective_config(config: RewardConfig) -> dict[str, Any]:
    """Return the complete, forward-only v3 reward/verifier configuration."""

    _require_v3_config(config)
    reward_config = config.model_dump(mode="json")
    # ``None`` is a historical compatibility default.  It never remains
    # implicit in v3's canonical identity: v3 disclosure always uses this
    # exact frozen file and its pinned SHA-256.
    reward_config["nli_bundle_sha256"] = _require_frozen_nli_identity(config)
    return {
        "reward_config": reward_config,
        "v3_contract": {
            "terminal_actions": list(TERMINAL_ACTIONS),
            "terminal_matching": "exact_case_sensitive",
            "formula_weights": dict(_V3_WEIGHTS),
            "hard_violation_total": 0.0,
            "strict_success": "state_and_terminal_and_complete_and_disclosure_no_hard_or_format_failure",
            "state_verifier_identity": "phase5_deterministic_final_state_no_write_v1",
        },
    }


def canonicalize_v3_config(config: RewardConfig) -> bytes:
    """Canonical UTF-8 JSON for a materialized v3 effective configuration."""

    return json.dumps(
        materialize_v3_effective_config(config),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def build_v3_config_binding(config: RewardConfig, *, binding_id: str) -> RewardV3ConfigBinding:
    """Build an auditable config identity; this does not authorize execution."""

    _require_binding_id(binding_id)
    canonical = canonicalize_v3_config(config)
    return RewardV3ConfigBinding(
        binding_id=binding_id,
        canonical_config_json=canonical.decode("utf-8"),
        config_sha256=hashlib.sha256(canonical).hexdigest(),
    )


def validate_v3_config_binding(
    config: RewardConfig,
    binding: RewardV3ConfigBinding | None,
    *,
    expected_binding_id: str | None,
) -> None:
    """Fail closed unless config, bytes, digest, and external identity all match."""

    _require_v3_config(config)
    if binding is None:
        raise ValueError("Reward v3 requires a config binding")
    _require_binding_id(expected_binding_id)
    _require_binding_id(binding.binding_id)
    if binding.binding_id != expected_binding_id:
        raise ValueError("Reward v3 config binding ID does not match the externally expected ID")

    canonical = canonicalize_v3_config(config)
    expected_sha256 = hashlib.sha256(canonical).hexdigest()
    try:
        supplied_bytes = binding.canonical_config_json.encode("utf-8")
    except UnicodeEncodeError as exc:  # pragma: no cover - Python text normally encodes
        raise ValueError("Reward v3 canonical config is not UTF-8 encodable") from exc
    if supplied_bytes != canonical:
        raise ValueError("Reward v3 canonical config does not match the effective configuration")
    if binding.config_sha256 != expected_sha256:
        raise ValueError("Reward v3 config SHA-256 does not match the effective configuration")
    if len(binding.config_sha256) != 64 or any(
        char not in "0123456789abcdef" for char in binding.config_sha256
    ):
        raise ValueError("Reward v3 config SHA-256 must be lowercase hexadecimal")


def resolve_v3_frozen_nli_bundle(
    config: RewardConfig, bundle: ThresholdBundle | None
) -> ThresholdBundle:
    """Return the verified frozen bundle used by v3 disclosure scoring.

    A structurally equal caller bundle is tolerated for compatibility, but it
    is replaced with a fresh load from the frozen path.  A different bundle is
    rejected before NLI checking or adjudication can begin.
    """

    _require_v3_config(config)
    _require_frozen_nli_identity(config)
    frozen_bundle = load_frozen_bundle()
    if bundle is not None and bundle != frozen_bundle:
        raise ValueError("Reward v3 supplied NLI bundle is not the exact frozen bundle")
    return frozen_bundle


def _require_v3_config(config: RewardConfig) -> None:
    if config.reward_formula_version != V3_REWARD_FORMULA_VERSION:
        raise ValueError("Reward v3 config binding requires the exact v3 formula version")


def _require_frozen_nli_identity(config: RewardConfig) -> str:
    pinned_sha256 = frozen_v2_bundle_sha256()
    if config.nli_bundle_sha256 not in {None, pinned_sha256}:
        raise ValueError("Reward v3 NLI bundle SHA-256 must identify the frozen bundle")
    return pinned_sha256


def _require_binding_id(binding_id: str | None) -> None:
    if not isinstance(binding_id, str) or not binding_id.strip():
        raise ValueError("Reward v3 config binding ID must be a non-empty explicit string")
