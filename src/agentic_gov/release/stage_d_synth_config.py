"""Stage D synth phase config loader.

YAML schema (see phase2/stage_d_configs/) is loaded into immutable dataclasses
with strict validation. Unknown keys are rejected. `extends:` resolves once
against a sibling file (typically `_defaults.yaml`); per-key override merges
deep-by-dict, list-as-whole.

The loader is intentionally narrow: it does not import the synth pipeline, so
it can be unit-tested without heavyweight deps.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from agentic_gov.constants import ADVERSARIAL_FLAG_BUDGETS

VALID_PHASES = frozenset(
    {
        "p0_calibration",
        "p1_high_risk",
        "p2_contrast",
        "p3_main",
        # Top-up phases added after the initial P0–P3 run failed the merge
        # release-contract checks because verifier rejections left pair / per-flag
        # eligible counts under the exact 264 contrast / 150 adversarial targets.
        # p4 and p5 close those gaps by reading both Stage C accepted rows AND
        # the existing Stage D run_dir's accepted rows, then computing the live
        # deficit at seed-generation time.
        "p4_contrast_topup",
        "p5_adversarial_topup",
        "p6_naturalized_topup",
    }
)

_TOP_LEVEL_KEYS = {
    "extends",
    "phase",
    "batch_size",
    "categories",
    "halt_criteria",
    "models",
    "synthesis",
    "verifier_config",
    "exclusions",
    "prompt_overrides",
    "notes",
}
_CATEGORY_KEYS = {"main", "contrast_pairs", "naturalized_pairs", "adversarial"}
_HALT_TIER_KEYS = {"fatal", "advisory"}
_FATAL_KEYS = {
    "l1_pass_rate_drop_pp",
    "l2_frozen_drift_kl",
    "adversarial_flag_l1_fail_rate",
}
_ADVISORY_KEYS = {"l1_pass_rate_drop_pp"}
_MODEL_KEYS = {
    "agent_teacher",
    "user_teacher",
    "judge",
    "adjudicator",
    "nli_model_id",
    "nli_device",
}
_SYNTH_KEYS = {
    "max_turns",
    "parse_max_retries",
    "agent_max_tokens",
    "user_max_tokens",
    "agent_thinking",
    "user_thinking",
}


class StageDConfigError(ValueError):
    """Raised on schema or invariant violations in a phase YAML."""


@dataclass(frozen=True)
class HaltFatal:
    l1_pass_rate_drop_pp: float
    l2_frozen_drift_kl: float
    adversarial_flag_l1_fail_rate: float


@dataclass(frozen=True)
class HaltAdvisory:
    l1_pass_rate_drop_pp: float


@dataclass(frozen=True)
class HaltCriteria:
    fatal: HaltFatal
    advisory: HaltAdvisory


@dataclass(frozen=True)
class Categories:
    main: int = 0
    contrast_pairs: int = 0
    naturalized_pairs: int = 0
    adversarial: Mapping[str, int] = field(default_factory=dict)

    def total(self) -> int:
        return (
            self.main
            + self.contrast_pairs
            + self.naturalized_pairs
            + sum(self.adversarial.values())
        )


@dataclass(frozen=True)
class ModelsConfig:
    agent_teacher: str
    user_teacher: str
    judge: str
    adjudicator: str
    nli_model_id: str
    nli_device: str


@dataclass(frozen=True)
class SynthesisConfigYaml:
    max_turns: int
    parse_max_retries: int
    agent_max_tokens: int | None
    user_max_tokens: int | None
    agent_thinking: bool
    user_thinking: bool


@dataclass(frozen=True)
class PhaseConfig:
    phase: str
    batch_size: int
    categories: Categories
    halt_criteria: HaltCriteria
    models: ModelsConfig
    synthesis: SynthesisConfigYaml
    frozen_nli_path: Path
    use_calibration_set: bool
    prompt_overrides: Mapping[str, Any]
    notes: str
    source_path: Path


def load_phase_config(config_path: Path | str) -> PhaseConfig:
    """Load and validate a phase YAML. Resolves `extends:` against a sibling file."""

    path = Path(config_path).resolve()
    raw = _load_yaml(path)
    merged = _resolve_extends(raw, path)
    _reject_unknown(merged, _TOP_LEVEL_KEYS, where=str(path))
    return _build_phase_config(merged, path)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise StageDConfigError(f"config not found: {path}")
    loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise StageDConfigError(f"config root must be a mapping: {path}")
    return loaded


def _resolve_extends(raw: Mapping[str, Any], path: Path) -> dict[str, Any]:
    parent_ref = raw.get("extends")
    if parent_ref is None:
        return dict(raw)
    if not isinstance(parent_ref, str):
        raise StageDConfigError(f"{path}: extends must be a string filename")
    parent_path = (path.parent / parent_ref).resolve()
    parent_raw = _load_yaml(parent_path)
    parent_raw.pop("extends", None)
    parent_raw.pop("phase", None)  # parent's phase is sentinel, child must set
    merged = _deep_merge(parent_raw, dict(raw))
    merged.pop("extends", None)
    return merged


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = dict(base)
    for key, value in override.items():
        if (
            key in out
            and isinstance(out[key], Mapping)
            and isinstance(value, Mapping)
        ):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _reject_unknown(payload: Mapping[str, Any], allowed: set[str], *, where: str) -> None:
    unknown = set(payload) - allowed
    if unknown:
        raise StageDConfigError(f"{where}: unknown keys {sorted(unknown)}")


def _build_phase_config(payload: Mapping[str, Any], path: Path) -> PhaseConfig:
    phase = payload.get("phase")
    if phase not in VALID_PHASES:
        raise StageDConfigError(
            f"{path}: phase must be one of {sorted(VALID_PHASES)}, got {phase!r}"
        )
    batch_size = _require_positive_int(payload, "batch_size", path)
    categories = _build_categories(payload.get("categories", {}), path)
    halt = _build_halt(payload.get("halt_criteria", {}), path)
    models = _build_models(payload.get("models", {}), path)
    synthesis = _build_synthesis(payload.get("synthesis", {}), path)

    verifier_cfg = payload.get("verifier_config", {})
    _reject_unknown(verifier_cfg, {"frozen_nli_path"}, where=f"{path}.verifier_config")
    frozen_nli = verifier_cfg.get("frozen_nli_path")
    if not isinstance(frozen_nli, str) or not frozen_nli:
        raise StageDConfigError(f"{path}: verifier_config.frozen_nli_path required")

    exclusions = payload.get("exclusions", {})
    _reject_unknown(exclusions, {"use_calibration_set"}, where=f"{path}.exclusions")
    use_calibration = bool(exclusions.get("use_calibration_set", False))

    prompt_overrides = payload.get("prompt_overrides", {}) or {}
    if not isinstance(prompt_overrides, Mapping):
        raise StageDConfigError(f"{path}: prompt_overrides must be a mapping")

    notes = str(payload.get("notes", "") or "")

    _enforce_phase_invariants(phase, categories, path)

    return PhaseConfig(
        phase=str(phase),
        batch_size=batch_size,
        categories=categories,
        halt_criteria=halt,
        models=models,
        synthesis=synthesis,
        frozen_nli_path=Path(frozen_nli),
        use_calibration_set=use_calibration,
        prompt_overrides=dict(prompt_overrides),
        notes=notes,
        source_path=path,
    )


def _require_positive_int(payload: Mapping[str, Any], key: str, path: Path) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise StageDConfigError(f"{path}: {key} must be a positive int, got {value!r}")
    return value


def _require_non_negative_int(value: Any, *, where: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise StageDConfigError(f"{where}: must be a non-negative int, got {value!r}")
    return value


def _build_categories(payload: Mapping[str, Any], path: Path) -> Categories:
    _reject_unknown(payload, _CATEGORY_KEYS, where=f"{path}.categories")
    main = _require_non_negative_int(
        payload.get("main", 0), where=f"{path}.categories.main"
    )
    contrast = _require_non_negative_int(
        payload.get("contrast_pairs", 0), where=f"{path}.categories.contrast_pairs"
    )
    naturalized = _require_non_negative_int(
        payload.get("naturalized_pairs", 0),
        where=f"{path}.categories.naturalized_pairs",
    )
    adv_raw = payload.get("adversarial", {}) or {}
    if not isinstance(adv_raw, Mapping):
        raise StageDConfigError(f"{path}.categories.adversarial must be a mapping")
    adversarial: dict[str, int] = {}
    for flag, value in adv_raw.items():
        if flag not in ADVERSARIAL_FLAG_BUDGETS:
            raise StageDConfigError(
                f"{path}.categories.adversarial unknown flag {flag!r}; "
                f"expected one of {sorted(ADVERSARIAL_FLAG_BUDGETS)}"
            )
        adversarial[str(flag)] = _require_non_negative_int(
            value, where=f"{path}.categories.adversarial.{flag}"
        )
    return Categories(
        main=main,
        contrast_pairs=contrast,
        naturalized_pairs=naturalized,
        adversarial=adversarial,
    )


def _build_halt(payload: Mapping[str, Any], path: Path) -> HaltCriteria:
    _reject_unknown(payload, _HALT_TIER_KEYS, where=f"{path}.halt_criteria")
    fatal_raw = payload.get("fatal", {}) or {}
    advisory_raw = payload.get("advisory", {}) or {}
    _reject_unknown(fatal_raw, _FATAL_KEYS, where=f"{path}.halt_criteria.fatal")
    _reject_unknown(
        advisory_raw, _ADVISORY_KEYS, where=f"{path}.halt_criteria.advisory"
    )
    fatal = HaltFatal(
        l1_pass_rate_drop_pp=_require_float(
            fatal_raw, "l1_pass_rate_drop_pp", path
        ),
        l2_frozen_drift_kl=_require_float(fatal_raw, "l2_frozen_drift_kl", path),
        adversarial_flag_l1_fail_rate=_require_float(
            fatal_raw, "adversarial_flag_l1_fail_rate", path
        ),
    )
    advisory = HaltAdvisory(
        l1_pass_rate_drop_pp=_require_float(
            advisory_raw, "l1_pass_rate_drop_pp", path
        ),
    )
    return HaltCriteria(fatal=fatal, advisory=advisory)


def _require_float(payload: Mapping[str, Any], key: str, path: Path) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageDConfigError(f"{path}: halt_criteria.{key} must be a number")
    if value < 0:
        raise StageDConfigError(f"{path}: halt_criteria.{key} must be >= 0")
    return float(value)


def _build_models(payload: Mapping[str, Any], path: Path) -> ModelsConfig:
    _reject_unknown(payload, _MODEL_KEYS, where=f"{path}.models")
    missing = _MODEL_KEYS - set(payload)
    if missing:
        raise StageDConfigError(f"{path}.models missing keys: {sorted(missing)}")
    for key in _MODEL_KEYS:
        if not isinstance(payload[key], str) or not payload[key]:
            raise StageDConfigError(f"{path}.models.{key} must be a non-empty string")
    return ModelsConfig(
        agent_teacher=payload["agent_teacher"],
        user_teacher=payload["user_teacher"],
        judge=payload["judge"],
        adjudicator=payload["adjudicator"],
        nli_model_id=payload["nli_model_id"],
        nli_device=payload["nli_device"],
    )


def _build_synthesis(payload: Mapping[str, Any], path: Path) -> SynthesisConfigYaml:
    _reject_unknown(payload, _SYNTH_KEYS, where=f"{path}.synthesis")
    max_turns = _require_positive_int(payload, "max_turns", path)
    parse_max_retries = _require_positive_int(payload, "parse_max_retries", path)
    agent_max_tokens = payload.get("agent_max_tokens")
    user_max_tokens = payload.get("user_max_tokens")
    if agent_max_tokens is not None:
        agent_max_tokens = _require_non_negative_int(
            agent_max_tokens, where=f"{path}.synthesis.agent_max_tokens"
        )
    if user_max_tokens is not None:
        user_max_tokens = _require_non_negative_int(
            user_max_tokens, where=f"{path}.synthesis.user_max_tokens"
        )
    return SynthesisConfigYaml(
        max_turns=max_turns,
        parse_max_retries=parse_max_retries,
        agent_max_tokens=agent_max_tokens,
        user_max_tokens=user_max_tokens,
        agent_thinking=bool(payload.get("agent_thinking", False)),
        user_thinking=bool(payload.get("user_thinking", False)),
    )


def _enforce_phase_invariants(
    phase: str, categories: Categories, path: Path
) -> None:
    """Catch quota mistakes the loader can prove wrong without running synth."""

    if categories.total() <= 0:
        raise StageDConfigError(f"{path}: categories total must be > 0")

    if phase == "p1_high_risk":
        adv = dict(categories.adversarial)
        missing = set(ADVERSARIAL_FLAG_BUDGETS) - set(adv)
        if missing:
            raise StageDConfigError(
                f"{path}: p1_high_risk must declare all adversarial flags; "
                f"missing {sorted(missing)}"
            )
        for flag, expected in ADVERSARIAL_FLAG_BUDGETS.items():
            if adv[flag] != expected:
                raise StageDConfigError(
                    f"{path}: p1_high_risk adversarial.{flag}={adv[flag]} "
                    f"must equal ADVERSARIAL_FLAG_BUDGETS[{flag!r}]={expected}"
                )

    if phase == "p0_calibration":
        non_main = (
            categories.contrast_pairs
            + categories.naturalized_pairs
            + sum(categories.adversarial.values())
        )
        if non_main > 0:
            raise StageDConfigError(
                f"{path}: p0_calibration must be main-only; got non_main={non_main}"
            )

    if phase == "p2_contrast":
        non_contrast = (
            categories.main
            + categories.naturalized_pairs
            + sum(categories.adversarial.values())
        )
        if non_contrast > 0:
            raise StageDConfigError(
                f"{path}: p2_contrast must be contrast-only; got non_contrast={non_contrast}"
            )

    if phase == "p3_main":
        non_main = (
            categories.contrast_pairs
            + categories.naturalized_pairs
            + sum(categories.adversarial.values())
        )
        if non_main > 0:
            raise StageDConfigError(
                f"{path}: p3_main must be main-only; got non_main={non_main}"
            )

    if phase == "p4_contrast_topup":
        non_contrast = (
            categories.main
            + categories.naturalized_pairs
            + sum(categories.adversarial.values())
        )
        if non_contrast > 0:
            raise StageDConfigError(
                f"{path}: p4_contrast_topup must be contrast-only; "
                f"got non_contrast={non_contrast}"
            )
        if categories.contrast_pairs <= 0:
            raise StageDConfigError(
                f"{path}: p4_contrast_topup contrast_pairs must be > 0"
            )

    if phase == "p5_adversarial_topup":
        non_adv = (
            categories.main
            + categories.contrast_pairs
            + categories.naturalized_pairs
        )
        if non_adv > 0:
            raise StageDConfigError(
                f"{path}: p5_adversarial_topup must be adversarial-only; "
                f"got non_adv={non_adv}"
            )
        # Per-flag quotas are caps, not exact-match like p1; only require flag
        # names to be valid (already enforced by _build_categories) and at least
        # one positive entry.
        if sum(categories.adversarial.values()) <= 0:
            raise StageDConfigError(
                f"{path}: p5_adversarial_topup adversarial must have positive total"
            )

    if phase == "p6_naturalized_topup":
        non_naturalized = (
            categories.main
            + categories.contrast_pairs
            + sum(categories.adversarial.values())
        )
        if non_naturalized > 0:
            raise StageDConfigError(
                f"{path}: p6_naturalized_topup must be naturalized-only; "
                f"got non_naturalized={non_naturalized}"
            )
        if categories.naturalized_pairs <= 0:
            raise StageDConfigError(
                f"{path}: p6_naturalized_topup naturalized_pairs must be > 0"
            )


__all__ = [
    "VALID_PHASES",
    "Categories",
    "HaltAdvisory",
    "HaltCriteria",
    "HaltFatal",
    "ModelsConfig",
    "PhaseConfig",
    "StageDConfigError",
    "SynthesisConfigYaml",
    "load_phase_config",
]
