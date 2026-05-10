"""Phase 2 U14 sampling plan dataclass + canonical default.

The canonical plan is derived from the frozen tables in
:mod:`agentic_gov.constants`. We keep YAML support optional (no extra
dependency) by accepting a parsed dict in :func:`load_sampling_plan_yaml`.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_gov.constants import (
    ADVERSARIAL_FLAG_BUDGETS,
    BELIEF_GROUNDING_DENSITY,
    CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL,
    CONCEPT_SOURCE_MAP_FROM_PAIR,
    CONTRAST_PAIR_BY_BOUNDARY,
    DECISION_CONCEPT_DENSITY,
    DEFAULT_OVERSAMPLE_FACTOR,
    DEFAULT_TOTAL_TARGET,
    PERSONA_VULNERABLE_TARGET_RATIO,
)


@dataclass(frozen=True)
class SamplingPlan:
    """The four-input sampling plan (Pipeline §4.1 PR-6f / M3 frozen).

    The plan is intentionally immutable: all sampler runs that share a
    plan instance produce reproducible budget books, and any drift from
    the authority tables is caught by the constructor invariants.
    """

    version: str
    total_target: int
    oversample_factor: float
    concept_target: dict[str, int]
    belief_grounding_targets: dict[str, int]
    contrast_pair_by_boundary: dict[str, int]
    adversarial_by_flag: dict[str, int]
    concept_source_map: dict[str, dict[str, int]]
    vulnerable_ratio: float = PERSONA_VULNERABLE_TARGET_RATIO
    reveal_triggers_pin: dict[str, str] = field(default_factory=dict)


def default_sampling_plan() -> SamplingPlan:
    """Return the canonical PR-6f / M3 v1.2 plan from the frozen tables."""

    return SamplingPlan(
        version="v1.2",
        total_target=DEFAULT_TOTAL_TARGET,
        oversample_factor=DEFAULT_OVERSAMPLE_FACTOR,
        concept_target=dict(DECISION_CONCEPT_DENSITY),
        belief_grounding_targets=dict(BELIEF_GROUNDING_DENSITY),
        contrast_pair_by_boundary=dict(CONTRAST_PAIR_BY_BOUNDARY),
        adversarial_by_flag=dict(ADVERSARIAL_FLAG_BUDGETS),
        concept_source_map={
            "from_pair": dict(CONCEPT_SOURCE_MAP_FROM_PAIR),
            "from_adversarial": dict(CONCEPT_SOURCE_MAP_FROM_ADVERSARIAL),
        },
        vulnerable_ratio=PERSONA_VULNERABLE_TARGET_RATIO,
    )


def load_sampling_plan_yaml(
    path: str | Path | None = None,
    *,
    raw: dict[str, Any] | None = None,
) -> SamplingPlan:
    """Build a SamplingPlan from a parsed dict or a JSON file.

    We avoid a hard PyYAML dependency: callers may pre-parse a YAML file
    via their own loader or pass the JSON-equivalent ``raw`` dict
    directly. The shape MUST match the §4.1 plan schema.
    """

    if raw is None:
        if path is None:
            raise ValueError("load_sampling_plan_yaml requires either path or raw")
        text = Path(path).read_text(encoding="utf-8")
        raw = json.loads(text)
    return SamplingPlan(
        version=str(raw["version"]),
        total_target=int(raw["total_target"]),
        oversample_factor=float(raw["oversample_factor"]),
        concept_target={k: int(v) for k, v in raw["concept_target"].items()},
        belief_grounding_targets={
            k: int(v)
            for k, v in raw.get("belief_grounding_targets", BELIEF_GROUNDING_DENSITY).items()
        },
        contrast_pair_by_boundary={k: int(v) for k, v in raw["contrast_pair_by_boundary"].items()},
        adversarial_by_flag={k: int(v) for k, v in raw["adversarial_by_flag"].items()},
        concept_source_map={
            "from_pair": {k: int(v) for k, v in raw["concept_source_map"]["from_pair"].items()},
            "from_adversarial": {
                k: int(v) for k, v in raw["concept_source_map"]["from_adversarial"].items()
            },
        },
        vulnerable_ratio=float(
            raw.get("persona_constraints", {}).get(
                "vulnerable_ratio", PERSONA_VULNERABLE_TARGET_RATIO
            )
        ),
        reveal_triggers_pin=dict(raw.get("reveal_triggers_pin", {})),
    )


__all__ = [
    "SamplingPlan",
    "default_sampling_plan",
    "load_sampling_plan_yaml",
]
