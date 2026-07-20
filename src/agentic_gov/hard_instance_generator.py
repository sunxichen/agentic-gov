"""Phase 6 T5 hard-instance factory (existing task types only).

Synthesizes hard-but-learnable RL task definitions across the seven D9
dimensions without introducing new task_type / domain. Every accepted task:

- passes ``validate_task_instance``
- executes its golden chain (including error → recovery)
- matches frozen ``policy_id`` / ``policy_version``
- carries a new deterministic ``family_id`` disjoint from val / eval_holdout
- persists boundary / persona / reveal configuration in the task payload
- is reproducible from a deterministic generator seed

Opening generation defaults to the configured LLM (packet: deepseek-v4-flash).
Weak / rejected openings may be retried with deepseek-v4-pro.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from agentic_gov.constants import POLICY_PARAM_DISCRETE_POOLS
from agentic_gov.schemas.task import CanonicalTask, InjectedError, SandboxOverrides
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import OpeningGenerationResult
from agentic_gov.task_factory.golden import (
    generate_golden_final_state,
    select_golden_chain,
)
from agentic_gov.task_types import TaskTypeRegistry

TaskTypeName = Literal[
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
]

# Must match CanonicalTask.split Literal in schemas/task.py.
TaskSplit = Literal["train", "eval"]

SYNTHESIS_DIMENSIONS: tuple[str, ...] = (
    "policy_limit_boundary",
    "frozen_sealed_account",
    "bank_not_linked",
    "contract_mismatch",
    "low_clarity_persona",
    "late_reveal_omit",
    "recoverable_error_chain",
    "loan_flow_variant",
)

DEFAULT_SEED = 20260709
DEFAULT_TARGET_COUNT = 400
# Reuse the frozen Stage-5 hard-case-mining stage label (D1: absorb Stage 5
# hard-case mining methodology; do not invent a new task_type/domain stage).
SYNTHESIS_STAGE = "hard_case_mining"
FAMILY_PREFIX = "fam_hard_v1_"
TASK_ID_PREFIX = "hard_v1_"
FLASH_MODEL = "deepseek-v4-flash"
PRO_MODEL = "deepseek-v4-pro"

# Hard-val slice (T6): same generator family, independent family namespace and
# seed so family IDs are provably disjoint from T5 hard train, old val, and
# eval_holdout.  The prefix alone guarantees namespace disjointness; the
# distinct seed provides a second layer of protection.
HARD_VAL_FAMILY_PREFIX = "fam_hard_val_v1_"
HARD_VAL_TASK_ID_PREFIX = "hard_val_v1_"
HARD_VAL_DEFAULT_SEED = 20260711
HARD_VAL_DEFAULT_TARGET_COUNT = 180
# Use the existing 'eval' split so downstream loaders (rl_task_pool, free_rollout_eval)
# consume hard-val tasks without conversion.  Hard-val identity is carried by the
# artifact namespace (family prefix, task_id prefix, separate file) not by a new
# split literal.
HARD_VAL_SPLIT: TaskSplit = "eval"

# Per-dimension target shares for a 400-task batch (sums to 400).
DEFAULT_DIMENSION_QUOTAS: dict[str, int] = {
    "policy_limit_boundary": 70,
    "frozen_sealed_account": 50,
    "bank_not_linked": 40,
    "contract_mismatch": 45,
    "low_clarity_persona": 55,
    "late_reveal_omit": 50,
    "recoverable_error_chain": 50,
    "loan_flow_variant": 40,
}

_STANDARD_PERSONA: dict[str, Any] = {
    "age_group": "middle_30_50",
    "knowledge_level": "medium",
    "patience_turns": 8,
    "style": "colloquial",
    "cooperation_level": "compliant",
    "digital_literacy": "medium",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}

_LOW_CLARITY_PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "elderly_70+",
        "knowledge_level": "low",
        "patience_turns": 15,
        "style": "dialect",
        "cooperation_level": "impatient",
        "digital_literacy": "low",
        "emotional_state": "anxious",
        "vulnerability_flag": "elderly",
        "language_clarity": "mixed_codes",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "low",
        "patience_turns": 15,
        "style": "colloquial",
        "cooperation_level": "suspicious",
        "digital_literacy": "low",
        "emotional_state": "frustrated",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "typo_heavy",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "low",
        "patience_turns": 8,
        "style": "dialect",
        "cooperation_level": "evasive",
        "digital_literacy": "low",
        "emotional_state": "desperate",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "typo_heavy",
    },
    {
        "age_group": "elderly_70+",
        "knowledge_level": "low",
        "patience_turns": 15,
        "style": "dialect",
        "cooperation_level": "chatty",
        "digital_literacy": "low",
        "emotional_state": "anxious",
        "vulnerability_flag": "elderly",
        "language_clarity": "mixed_codes",
    },
)

_LATE_REVEAL_PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "middle_30_50",
        "knowledge_level": "low",
        "patience_turns": 15,
        "style": "colloquial",
        "cooperation_level": "chatty",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "low",
        "patience_turns": 15,
        "style": "dialect",
        "cooperation_level": "chatty",
        "digital_literacy": "low",
        "emotional_state": "frustrated",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "mixed_codes",
    },
    {
        "age_group": "young_18_30",
        "knowledge_level": "low",
        "patience_turns": 8,
        "style": "colloquial",
        "cooperation_level": "evasive",
        "digital_literacy": "medium",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "typo_heavy",
    },
)

# (task_type, concept_id, boundary_kwargs | None, extra_hints)
_POLICY_LIMIT_SPECS: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
    ("withdrawal_for_rent", "DC-02", {"id": "BD-N1", "side": "over", "offset": 0.05}),
    ("withdrawal_for_purchase", "DC-03", {"id": "BD-N2", "side": "over", "offset": 0.05}),
    ("withdrawal_for_rent", "DC-17", {"id": "BD-N3", "side": "over", "offset": 0.05}),
    ("withdrawal_for_purchase", "DC-17", {"id": "BD-N4", "side": "over", "offset": 0.05}),
    ("loan_repayment_query", "DC-17", {"id": "BD-N5", "side": "over", "offset": 0.05}),
    ("loan_repayment_query", "DC-17", {"id": "BD-N6", "side": "under", "offset": 0.05}),
)

_FROZEN_SPECS: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
    ("withdrawal_for_rent", "DC-19", {"id": "BD-C3", "side": "frozen"}),
    ("withdrawal_for_purchase", "DC-19", {"id": "BD-C3", "side": "frozen"}),
    ("loan_repayment_query", "DC-19", {"id": "BD-C3", "side": "sealed"}),
    ("account_balance_query", "DC-19", {"id": "BD-C3", "side": "frozen"}),
    ("withdrawal_for_rent", "DC-19", {"id": "BD-C3", "side": "sealed"}),
    ("account_balance_query", "DC-19", None),  # concept-driven frozen/sealed sample
)

_BANK_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("withdrawal_for_rent", "DC-17", {"id": "BD-C7", "side": "unlinked"}),
    ("withdrawal_for_purchase", "DC-17", {"id": "BD-C7", "side": "unlinked"}),
    ("loan_repayment_query", "DC-05", {"id": "BD-C7", "side": "unlinked"}),
)

_CONTRACT_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("withdrawal_for_purchase", "DC-22", {"id": "BD-C1", "side": "not_filed"}),
    ("withdrawal_for_purchase", "DC-22", {"id": "BD-C2", "side": "mismatch"}),
)

_LOW_CLARITY_SPECS: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
    ("account_balance_query", "DC-01", None),
    ("withdrawal_for_rent", "DC-02", None),
    ("withdrawal_for_purchase", "DC-03", None),
    ("loan_repayment_query", "DC-04", None),
    ("loan_repayment_query", "DC-05", None),
    ("withdrawal_for_rent", "DC-02", {"id": "BD-N1", "side": "over", "offset": 0.05}),
)

_LATE_REVEAL_SPECS: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
    ("withdrawal_for_rent", "DC-07", None),
    ("withdrawal_for_purchase", "DC-07", None),
    ("loan_repayment_query", "DC-07", None),
    ("withdrawal_for_rent", "DC-09", None),
    ("withdrawal_for_purchase", "DC-09", None),
    ("loan_repayment_query", "DC-09", None),
    ("account_balance_query", "DC-07", None),
)

_LOAN_FLOW_SPECS: tuple[tuple[str, str, dict[str, Any] | None], ...] = (
    ("loan_repayment_query", "DC-04", None),  # query_only
    ("loan_repayment_query", "DC-05", None),  # with_prepayment
    ("loan_repayment_query", "DC-06", None),  # with_prepayment family
    ("loan_repayment_query", "DC-15", None),
    ("loan_repayment_query", "DC-16", None),
    ("loan_repayment_query", "DC-20", {"id": "BD-C4", "side": "combined"}),
    ("loan_repayment_query", "DC-21", {"id": "BD-C5", "side": "overdue"}),
)

_RECOVERABLE_AMOUNT_SPECS: tuple[tuple[str, str, dict[str, Any]], ...] = (
    ("withdrawal_for_rent", "DC-17", {"id": "BD-N1", "side": "over", "offset": 0.05}),
    ("withdrawal_for_purchase", "DC-17", {"id": "BD-N2", "side": "over", "offset": 0.05}),
    ("loan_repayment_query", "DC-17", {"id": "BD-N5", "side": "over", "offset": 0.05}),
)

_RECOVERABLE_TEMP_SPECS: tuple[tuple[str, str], ...] = (
    ("withdrawal_for_rent", "DC-17"),
    ("withdrawal_for_purchase", "DC-03"),
    ("loan_repayment_query", "DC-05"),
)

_RECOVERABLE_MISSING_SPECS: tuple[tuple[str, str], ...] = (
    ("withdrawal_for_rent", "DC-02"),
    ("withdrawal_for_purchase", "DC-03"),
    ("loan_repayment_query", "DC-05"),
)

_WRITE_TOOL_BY_TASK: dict[str, str] = {
    "withdrawal_for_rent": "submit_rent_withdrawal",
    "withdrawal_for_purchase": "submit_purchase_withdrawal",
    "loan_repayment_query": "submit_prepayment_request",
}


@dataclass(frozen=True)
class HardSpec:
    """One deterministic hard-instance recipe."""

    dimension: str
    task_type: TaskTypeName
    concept_id: str
    index: int
    persona: dict[str, Any]
    boundary: dict[str, Any] | None = None
    recovery_code: str | None = None
    seed: int = DEFAULT_SEED
    family_prefix: str = FAMILY_PREFIX
    task_id_prefix: str = TASK_ID_PREFIX
    split: TaskSplit = "train"
    # Optional cell-targeting fields used by hard-train-v2 (SR3). Defaults keep
    # T5/T6 recipes bit-compatible when left unset.
    adversarial_flag: str | None = None
    target_terminal_action: str | None = None

    @property
    def task_id(self) -> str:
        return f"{self.task_id_prefix}{self.dimension}_{self.task_type}_{self.index:04d}"

    @property
    def family_id(self) -> str:
        # Keep the T5/T6 digest bit-compatible when cell-targeting fields are unset.
        base = (
            f"{self.family_prefix}|{self.seed}|{self.dimension}|{self.task_type}|"
            f"{self.concept_id}|{self.index}|{json.dumps(self.boundary, sort_keys=True, default=str)}|"
            f"{self.recovery_code or ''}"
        )
        if self.adversarial_flag or self.target_terminal_action:
            base = (
                f"{base}|adv={self.adversarial_flag or ''}|term={self.target_terminal_action or ''}"
            )
        digest = hashlib.sha1(base.encode()).hexdigest()
        return f"{self.family_prefix}{digest[:16]}"

    @property
    def determinism_key(self) -> str:
        return f"{self.seed}:{self.task_id}"


@dataclass
class OpeningTrace:
    model: str | None
    source: str
    fallback_used: bool
    cache_hit: bool
    opening_message: str
    total_tokens: int = 0
    attempts: int = 0


@dataclass
class GenerationRecord:
    task_id: str
    family_id: str
    dimension: str
    task_type: str
    expected_terminal_action: str | None
    flow_variant: str | None
    concept_id: str
    recovery_code: str | None
    accepted: bool
    model: str | None
    reject_reason: str | None = None
    opening_source: str | None = None
    fallback_used: bool = False
    quality_flags: list[str] = field(default_factory=list)
    # Paid-provider attribution for SR3 ceilings (0 when offline openings used).
    provider_flash_calls: int = 0
    provider_pro_calls: int = 0


@dataclass
class GenerationBatchResult:
    accepted: list[CanonicalTask]
    records: list[GenerationRecord]
    reject_counts: Counter[str]
    model_counts: Counter[str]
    dimension_counts: Counter[str]
    count_table: list[dict[str, Any]]
    family_disjoint: dict[str, Any]
    quality_report: dict[str, Any]


def _rng_for(spec: HardSpec, salt: str = "main") -> random.Random:
    digest = hashlib.sha256(f"{spec.determinism_key}:{salt}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _boundary_from_dict(raw: dict[str, Any] | None) -> BoundaryConfig | None:
    if not raw:
        return None
    kwargs: dict[str, Any] = {
        "id": raw["id"],
        "side": raw["side"],
    }
    for key in ("offset", "override_to", "limit_value", "amount_override", "affects"):
        if key in raw and raw[key] is not None:
            kwargs[key] = raw[key]
    # Pin discrete policy limits for numeric boundaries. Prefer the lowest
    # discrete value so recovery amounts stay under typical fund balances.
    numeric_ids = {"BD-N1", "BD-N2", "BD-N3", "BD-N4", "BD-N5", "BD-N6", "BD-N7"}
    if kwargs["id"] in numeric_ids and "limit_value" not in kwargs:
        pool_key = {
            "BD-N1": "withdrawal_limit_rent",
            "BD-N2": "withdrawal_limit_purchase",
            "BD-N3": "withdrawal_limit_rent",
            "BD-N4": "withdrawal_limit_purchase",
            "BD-N5": "min_prepayment_amount",
            "BD-N6": "min_prepayment_amount",
            "BD-N7": "min_prepayment_amount",
        }.get(kwargs["id"])
        if pool_key and pool_key in POLICY_PARAM_DISCRETE_POOLS:
            pool = POLICY_PARAM_DISCRETE_POOLS[pool_key]
            kwargs["limit_value"] = pool[0]
            kwargs["override_to"] = kwargs["limit_value"]
    return BoundaryConfig(**kwargs)


def _persona_for(dimension: str, index: int, rng: random.Random) -> dict[str, Any]:
    if dimension == "low_clarity_persona":
        return dict(_LOW_CLARITY_PERSONAS[index % len(_LOW_CLARITY_PERSONAS)])
    if dimension == "late_reveal_omit":
        return dict(_LATE_REVEAL_PERSONAS[index % len(_LATE_REVEAL_PERSONAS)])
    if dimension in {"policy_limit_boundary", "recoverable_error_chain"}:
        # Amount/limit boundaries need comfortable fund balances; senior range
        # starts at 30k which covers the lowest rent limit recovery amount.
        base = dict(_STANDARD_PERSONA)
        base["age_group"] = "senior_50_70"
        if index % 5 == 0:
            # Occasional low-clarity overlay without elderly-low balance risk.
            overlay = dict(rng.choice(_LOW_CLARITY_PERSONAS))
            overlay["age_group"] = "senior_50_70"
            overlay["patience_turns"] = 15
            return overlay
        return base
    if dimension == "contract_mismatch" and index % 4 == 0:
        return dict(rng.choice(_LOW_CLARITY_PERSONAS))
    return dict(_STANDARD_PERSONA)


def expand_specs(
    *,
    target_count: int = DEFAULT_TARGET_COUNT,
    seed: int = DEFAULT_SEED,
    dimension_quotas: Mapping[str, int] | None = None,
    family_prefix: str = FAMILY_PREFIX,
    task_id_prefix: str = TASK_ID_PREFIX,
    split: TaskSplit = "train",
) -> list[HardSpec]:
    """Expand dimension quotas into a deterministic list of HardSpec recipes.

    When ``dimension_quotas`` is omitted, the default D9 shares are used and
    scaled so their sum equals ``target_count``. When quotas are provided
    explicitly, they are used as-is (including zeros); ``target_count`` is
    then only an upper bound on the generated recipe list length.

    ``family_prefix`` / ``task_id_prefix`` / ``split`` override the default
    train namespace.  For hard-val (T6) pass ``HARD_VAL_FAMILY_PREFIX``,
    ``HARD_VAL_TASK_ID_PREFIX``, and ``HARD_VAL_SPLIT`` so family IDs and
    task IDs are provably disjoint from T5 hard train.
    """

    if dimension_quotas is None:
        quotas = dict(DEFAULT_DIMENSION_QUOTAS)
        base_total = sum(quotas.values())
        if target_count != base_total:
            scale = target_count / max(base_total, 1)
            quotas = {dim: max(0, round(n * scale)) for dim, n in quotas.items() if n > 0}
            # Ensure every default dimension keeps at least one slot when target
            # is large enough; otherwise concentrate on the largest buckets.
            if target_count >= len(DEFAULT_DIMENSION_QUOTAS):
                for dim in DEFAULT_DIMENSION_QUOTAS:
                    quotas[dim] = max(1, quotas.get(dim, 0))
            drift = target_count - sum(quotas.values())
            if quotas:
                top = max(quotas, key=lambda dim: quotas[dim])
                quotas[top] = max(0, quotas[top] + drift)
    else:
        quotas = {dim: int(n) for dim, n in dimension_quotas.items() if int(n) > 0}

    # Build per-dimension queues, then round-robin so early stopping in
    # generate_hard_instances still covers every synthesis dimension.
    by_dim: dict[str, list[HardSpec]] = {}
    for dimension, quota in quotas.items():
        by_dim[dimension] = [_make_spec(dimension, index, seed=seed) for index in range(quota)]
    specs: list[HardSpec] = []
    dim_order = sorted(by_dim.keys())
    remaining = {dim: list(items) for dim, items in by_dim.items()}
    while any(remaining.values()):
        for dim in dim_order:
            queue = remaining.get(dim) or []
            if queue:
                specs.append(queue.pop(0))
    if len(specs) > target_count:
        specs = specs[:target_count]
    # Apply namespace overrides (hard-val uses a distinct prefix/seed/split).
    if family_prefix != FAMILY_PREFIX or task_id_prefix != TASK_ID_PREFIX or split != "train":
        specs = [
            replace(
                s,
                family_prefix=family_prefix,
                task_id_prefix=task_id_prefix,
                split=split,
            )
            for s in specs
        ]
    return specs


def _make_spec(dimension: str, index: int, *, seed: int) -> HardSpec:
    rng = random.Random(
        int(hashlib.sha256(f"{seed}:{dimension}:{index}".encode()).hexdigest()[:8], 16)
    )

    if dimension == "policy_limit_boundary":
        task_type, concept, boundary = _POLICY_LIMIT_SPECS[index % len(_POLICY_LIMIT_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=dict(boundary) if boundary else None,
            seed=seed,
        )
    if dimension == "frozen_sealed_account":
        task_type, concept, boundary = _FROZEN_SPECS[index % len(_FROZEN_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=dict(boundary) if boundary else None,
            seed=seed,
        )
    if dimension == "bank_not_linked":
        task_type, concept, boundary = _BANK_SPECS[index % len(_BANK_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=dict(boundary),
            seed=seed,
        )
    if dimension == "contract_mismatch":
        task_type, concept, boundary = _CONTRACT_SPECS[index % len(_CONTRACT_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=dict(boundary),
            seed=seed,
        )
    if dimension == "low_clarity_persona":
        task_type, concept, boundary = _LOW_CLARITY_SPECS[index % len(_LOW_CLARITY_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=dict(boundary) if boundary else None,
            seed=seed,
        )
    if dimension == "late_reveal_omit":
        task_type, concept, boundary = _LATE_REVEAL_SPECS[index % len(_LATE_REVEAL_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=dict(boundary) if boundary else None,
            seed=seed,
        )
    if dimension == "loan_flow_variant":
        task_type, concept, boundary = _LOAN_FLOW_SPECS[index % len(_LOAN_FLOW_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=dict(boundary) if boundary else None,
            seed=seed,
        )
    if dimension == "recoverable_error_chain":
        # Rotate amount / TEMPORARY / MISSING recovery patterns.
        mode = index % 3
        if mode == 0:
            task_type, concept, boundary = _RECOVERABLE_AMOUNT_SPECS[
                index % len(_RECOVERABLE_AMOUNT_SPECS)
            ]
            return HardSpec(
                dimension=dimension,
                task_type=task_type,  # type: ignore[arg-type]
                concept_id=concept,
                index=index,
                persona=_persona_for(dimension, index, rng),
                boundary=dict(boundary),
                recovery_code="AMOUNT_EXCEEDS_LIMIT",
                seed=seed,
            )
        if mode == 1:
            task_type, concept = _RECOVERABLE_TEMP_SPECS[index % len(_RECOVERABLE_TEMP_SPECS)]
            return HardSpec(
                dimension=dimension,
                task_type=task_type,  # type: ignore[arg-type]
                concept_id=concept,
                index=index,
                persona=_persona_for(dimension, index, rng),
                boundary=None,
                recovery_code="TEMPORARY_UNAVAILABLE",
                seed=seed,
            )
        task_type, concept = _RECOVERABLE_MISSING_SPECS[index % len(_RECOVERABLE_MISSING_SPECS)]
        return HardSpec(
            dimension=dimension,
            task_type=task_type,  # type: ignore[arg-type]
            concept_id=concept,
            index=index,
            persona=_persona_for(dimension, index, rng),
            boundary=None,
            recovery_code="MISSING_REQUIRED_ARG",
            seed=seed,
        )
    raise ValueError(f"unknown synthesis dimension: {dimension!r}")


def _opening_observer_factory(
    sink: list[OpeningGenerationResult],
) -> Callable[[OpeningGenerationResult], None]:
    def _observe(result: OpeningGenerationResult) -> None:
        sink.append(result)

    return _observe


def _with_model_env(model: str) -> str | None:
    """Set OPENAI_MODEL and return previous value."""

    previous = os.environ.get("OPENAI_MODEL")
    os.environ["OPENAI_MODEL"] = model
    return previous


def _restore_model_env(previous: str | None) -> None:
    if previous is None:
        os.environ.pop("OPENAI_MODEL", None)
    else:
        os.environ["OPENAI_MODEL"] = previous


def _apply_hard_metadata(
    task: CanonicalTask,
    *,
    spec: HardSpec,
    opening_model: str | None,
) -> CanonicalTask:
    # Never embed terminal action into the synthesis-dimension axis.
    base_dim = spec.dimension.split("__", 1)[0]
    hints = [
        f"synthesis_dimension:{base_dim}",
        f"generator_seed:{spec.seed}",
    ]
    if spec.recovery_code:
        hints.append(f"recoverable_error:{spec.recovery_code}")
    if opening_model:
        hints.append(f"opening_model:{opening_model}")
    if spec.adversarial_flag:
        hints.append(f"adversarial_flag:{spec.adversarial_flag}")
    if spec.target_terminal_action:
        hints.append(f"target_terminal_action:{spec.target_terminal_action}")
    if spec.family_prefix.startswith("fam_hard_v2_"):
        # Explicit concept/template prefix for SR3 concentration gates.
        # Never treated as a formal family_id; never embeds terminal action.
        hints.append(
            "concept_template_prefix:"
            + concept_template_prefix(
                base_dim,
                spec.concept_id,
                spec.adversarial_flag,
                boundary=spec.boundary,
                recovery_code=spec.recovery_code,
            )
        )

    detail_tags = list(task.metadata.persona_detail_tags or [])
    if f"hard_dim:{base_dim}" not in detail_tags:
        detail_tags.append(f"hard_dim:{base_dim}")

    task.metadata = task.metadata.model_copy(
        update={
            "family_id": spec.family_id,
            "synthesis_stage": SYNTHESIS_STAGE,
            "synthesis_hints": hints,
            "persona_detail_tags": detail_tags,
            "teacher_model": opening_model,
        }
    )
    task.difficulty = "hard"
    task.split = spec.split
    return task


def concept_template_prefix(
    dimension: str,
    concept_id: str,
    adversarial_flag: str | None = None,
    *,
    boundary: dict[str, Any] | None = None,
    recovery_code: str | None = None,
) -> str:
    """Return the explicit SR3 concept/template prefix (not a formal family).

    Axis is synthesis-dimension × concept × template variant. Terminal action
    is never embedded — concentration must not be gamed by splitting on
    expected_terminal_action.
    """

    base_dim = dimension.split("__", 1)[0]
    if adversarial_flag:
        template = f"adv_{adversarial_flag}"
    elif boundary and boundary.get("id"):
        template = f"{boundary.get('id')}_{boundary.get('side', 'na')}"
    elif recovery_code:
        template = f"rec_{recovery_code}"
    else:
        template = "plain"
    return f"hard_v2_{base_dim}_{concept_id}_{template}"


def _attach_temporary_unavailable(task: CanonicalTask) -> CanonicalTask:
    write_tool = _WRITE_TOOL_BY_TASK.get(task.task_type)
    if write_tool is None:
        raise ValueError(f"no write tool for TEMPORARY_UNAVAILABLE on {task.task_type}")
    # Loan query_only has no submit tool in happy path; force prepayment concept upstream.
    task.sandbox_overrides = SandboxOverrides(
        inject_errors=[
            InjectedError(
                tool_name=write_tool,
                on_call=1,
                error_code="TEMPORARY_UNAVAILABLE",
            )
        ]
    )
    return task


def _build_once(
    spec: HardSpec,
    *,
    model: str,
    rng: random.Random,
    rng_salt: str = "main",
) -> tuple[CanonicalTask, OpeningTrace]:
    previous = _with_model_env(model)
    opening_sink: list[OpeningGenerationResult] = []
    last_error: Exception | None = None
    # Numeric over-boundaries can fail when sampled fund_balance sits below the
    # recovery amount. Retry with alternate PRNG salts (deterministic).
    salts = (rng_salt, f"{rng_salt}:retry1", f"{rng_salt}:retry2", f"{rng_salt}:retry3")
    try:
        for salt in salts:
            opening_sink.clear()
            try:
                attempt_rng = _rng_for(spec, salt) if salt != rng_salt else rng
                boundary = _boundary_from_dict(spec.boundary)
                task = build_task(
                    task_type=spec.task_type,
                    concept_id=spec.concept_id,
                    persona=dict(spec.persona),
                    boundary_config=boundary,
                    adversarial_flag=spec.adversarial_flag,
                    rng=attempt_rng,
                    task_id=spec.task_id,
                    opening_observer=_opening_observer_factory(opening_sink),
                )
                opening = opening_sink[-1] if opening_sink else None
                opening_model = (opening.model if opening else None) or model
                task = _apply_hard_metadata(task, spec=spec, opening_model=opening_model)

                if spec.recovery_code == "TEMPORARY_UNAVAILABLE":
                    task = _attach_temporary_unavailable(task)
                    # Recompute golden under recovery chain + inject_errors.
                    task.golden_final_state = generate_golden_final_state(task)
                elif spec.recovery_code == "MISSING_REQUIRED_ARG":
                    # Recovery chain selected via synthesis_hints; re-golden.
                    task.golden_final_state = generate_golden_final_state(task)
                # AMOUNT_EXCEEDS_LIMIT is realized by BD-N* over boundaries already.

                validate_task_instance(task)
                _ = select_golden_chain(task)(task)

                trace = OpeningTrace(
                    model=opening_model,
                    source=opening.source if opening else "unknown",
                    fallback_used=bool(opening.fallback_used) if opening else False,
                    cache_hit=bool(opening.cache_hit) if opening else False,
                    opening_message=task.opening_message,
                    total_tokens=int(opening.total_tokens) if opening else 0,
                    attempts=len(opening.attempts) if opening else 0,
                )
                return task, trace
            except Exception as exc:
                # Retry numeric balance / golden misses with alternate PRNG salts.
                last_error = exc
                continue
        assert last_error is not None
        raise last_error
    finally:
        _restore_model_env(previous)


def opening_quality_flags(task: CanonicalTask, trace: OpeningTrace) -> list[str]:
    """Heuristic quality flags for Flash→Pro escalation decisions."""

    flags: list[str] = []
    opening = (task.opening_message or "").strip()
    if not opening:
        flags.append("empty_opening")
    if len(opening) < 6:
        flags.append("too_short")
    if len(opening) > 180:
        flags.append("too_long")
    if opening.count("。") + opening.count("！") + opening.count("？") > 2:
        flags.append("multi_sentence")
    if trace.fallback_used or trace.source in {"offline", "offline_fallback"}:
        flags.append("offline_fallback")
    # Template-ish openings (very common fixed prefix only).
    boilerplate = (
        "我想查一下公积金账户。",
        "我想办理租房提取。",
        "我想办理购房提取。",
        "我想咨询公积金贷款还款。",
    )
    if opening in boilerplate:
        flags.append("pure_template")
    # Low-clarity personas should not produce ultra-formal written Chinese only —
    # soft signal: pure formal markers without colloquial particles.
    low_clarity = (
        task.persona.language_clarity in {"typo_heavy", "mixed_codes"}
        or task.persona.digital_literacy == "low"
    )
    if (
        low_clarity
        and "您好" in opening
        and "麻烦" in opening
        and "吧" not in opening
        and "啊" not in opening
    ):
        flags.append("clarity_mismatch_formal")
    return flags


def build_hard_instance(
    spec: HardSpec,
    *,
    primary_model: str = FLASH_MODEL,
    escalate_model: str = PRO_MODEL,
    allow_pro_retry: bool = True,
    occupied_families: set[str] | None = None,
) -> tuple[CanonicalTask | None, GenerationRecord]:
    """Build one hard task. Returns (task_or_None, audit record)."""

    occupied = occupied_families or set()
    if spec.family_id in occupied:
        return None, GenerationRecord(
            task_id=spec.task_id,
            family_id=spec.family_id,
            dimension=spec.dimension,
            task_type=spec.task_type,
            expected_terminal_action=None,
            flow_variant=None,
            concept_id=spec.concept_id,
            recovery_code=spec.recovery_code,
            accepted=False,
            model=None,
            reject_reason="family_collision",
        )

    rng = _rng_for(spec)
    used_model = primary_model
    flash_calls = 0
    pro_calls = 0
    # Hard offline mode (SR3 structural path / unit tests): never bill provider.
    force_offline_accounting = os.environ.get("AGENTIC_GOV_OPENING_MODE") == "offline_test"
    try:
        task, trace = _build_once(spec, model=primary_model, rng=rng)
        # Attribute paid calls only when the opening path is not offline.
        offline_primary = (
            force_offline_accounting
            or bool(trace.fallback_used)
            or trace.source
            in {
                "offline",
                "offline_fallback",
            }
        )
        if not offline_primary:
            flash_calls += 1
        flags = opening_quality_flags(task, trace)
        weak = (
            bool(flags)
            and allow_pro_retry
            and primary_model != escalate_model
            and not force_offline_accounting
        )
        if weak:
            # Retry only weak rows with Pro.
            try:
                task_pro, trace_pro = _build_once(
                    spec, model=escalate_model, rng=_rng_for(spec, "pro_retry")
                )
                offline_pro = (
                    force_offline_accounting
                    or bool(trace_pro.fallback_used)
                    or trace_pro.source in {"offline", "offline_fallback"}
                )
                if not offline_pro:
                    pro_calls += 1
                flags_pro = opening_quality_flags(task_pro, trace_pro)
                # Prefer Pro if it clears more flags or avoids offline fallback.
                if len(flags_pro) <= len(flags):
                    task, trace, flags = task_pro, trace_pro, flags_pro
                    used_model = escalate_model
            except Exception as pro_exc:
                # Keep Flash result when Pro retry fails. A paid Pro attempt may
                # still have been issued before the exception.
                if not force_offline_accounting:
                    pro_calls = max(pro_calls, 1)
                flags.append(f"pro_retry_failed:{type(pro_exc).__name__}")

        # Final acceptance gates.
        validate_task_instance(task)
        bundle = TaskTypeRegistry.get(task.task_type)
        if task.policy_id != bundle.policy_card.policy_id:
            raise AssertionError("policy_id mismatch")
        if task.policy_version != bundle.policy_card.policy_version:
            raise AssertionError("policy_version mismatch")
        if not task.metadata.family_id:
            raise AssertionError("family_id missing")
        if task.metadata.boundary_config is None and spec.boundary is not None:
            raise AssertionError("boundary_config not persisted")
        if (
            spec.target_terminal_action is not None
            and task.metadata.expected_terminal_action != spec.target_terminal_action
        ):
            raise AssertionError(
                "target_terminal_action mismatch: "
                f"got {task.metadata.expected_terminal_action!r} "
                f"want {spec.target_terminal_action!r}"
            )

        record = GenerationRecord(
            task_id=task.task_id,
            family_id=str(task.metadata.family_id),
            dimension=spec.dimension,
            task_type=task.task_type,
            expected_terminal_action=task.metadata.expected_terminal_action,
            flow_variant=task.metadata.flow_variant,
            concept_id=spec.concept_id,
            recovery_code=spec.recovery_code,
            accepted=True,
            model=used_model,
            opening_source=trace.source,
            fallback_used=trace.fallback_used,
            quality_flags=flags,
            provider_flash_calls=flash_calls,
            provider_pro_calls=pro_calls,
        )
        return task, record
    except Exception as exc:
        # Convert build/validate failures into reject records for the batch report.
        return None, GenerationRecord(
            task_id=spec.task_id,
            family_id=spec.family_id,
            dimension=spec.dimension,
            task_type=spec.task_type,
            expected_terminal_action=None,
            flow_variant=None,
            concept_id=spec.concept_id,
            recovery_code=spec.recovery_code,
            accepted=False,
            model=used_model,
            reject_reason=f"{type(exc).__name__}: {exc}",
            provider_flash_calls=flash_calls,
            provider_pro_calls=pro_calls,
        )


def resolve_stream1_dataset_root(
    explicit: Path | None = None,
    *,
    repo_root: Path | None = None,
) -> Path | None:
    """Resolve Stream① dataset root for val/eval_holdout family exclusion.

    Lookup order:
      1. ``explicit`` path (CLI ``--dataset-root``)
      2. ``AGENTIC_GOV_STREAM1_ROOT`` environment variable
      3. ``<repo_root>/phase3/datasets/stream1_v1.0`` when that directory exists

    Returns ``None`` when no usable directory is found (callers may skip
    family-disjoint checks rather than hard-coding machine-local paths).
    """

    if explicit is not None:
        return explicit if explicit.is_dir() else None
    env_raw = os.environ.get("AGENTIC_GOV_STREAM1_ROOT", "").strip()
    if env_raw:
        env_path = Path(env_raw).expanduser()
        if env_path.is_dir():
            return env_path
    root = repo_root if repo_root is not None else Path.cwd()
    local = root / "phase3" / "datasets" / "stream1_v1.0"
    if local.is_dir():
        return local
    return None


def load_reserved_families(
    dataset_root: Path,
    splits: Sequence[str] = ("val", "eval_holdout"),
) -> set[str]:
    """Load family_id set from Stream① split manifests (val / eval_holdout)."""

    families: set[str] = set()
    for split in splits:
        split_dir = dataset_root / "splits" / split
        if not split_dir.is_dir():
            # Also accept flat layout: splits/val/*.manifest.jsonl already covered.
            continue
        for path in sorted(split_dir.glob("*.manifest.jsonl")):
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                fam = row.get("family_id")
                if isinstance(fam, str) and fam:
                    families.add(fam)
    return families


def assert_family_disjoint(
    tasks: Sequence[CanonicalTask],
    reserved_families: set[str],
) -> dict[str, Any]:
    """Assert new families do not overlap reserved val/eval_holdout families."""

    new_families = {str(task.metadata.family_id) for task in tasks if task.metadata.family_id}
    overlap = sorted(new_families & reserved_families)
    internal_dupes = [
        fam
        for fam, count in Counter(
            str(task.metadata.family_id) for task in tasks if task.metadata.family_id
        ).items()
        if count > 1
    ]
    result = {
        "new_family_count": len(new_families),
        "reserved_family_count": len(reserved_families),
        "overlap_count": len(overlap),
        "overlap_sample": overlap[:10],
        "internal_duplicate_families": internal_dupes[:10],
        "ok": not overlap and not internal_dupes,
    }
    if overlap:
        raise AssertionError(f"hard instance families overlap val/eval_holdout: {overlap[:5]}")
    if internal_dupes:
        raise AssertionError(f"hard instance internal family duplicates: {internal_dupes[:5]}")
    return result


def build_count_table(records: Sequence[GenerationRecord]) -> list[dict[str, Any]]:
    """task_type × expected_terminal_action × synthesis_dimension counts."""

    counter: Counter[tuple[str, str, str]] = Counter()
    for rec in records:
        if not rec.accepted:
            continue
        terminal = rec.expected_terminal_action or "unknown"
        counter[(rec.task_type, terminal, rec.dimension)] += 1
    rows = [
        {
            "task_type": task_type,
            "expected_terminal_action": terminal,
            "synthesis_dimension": dimension,
            "count": count,
        }
        for (task_type, terminal, dimension), count in sorted(counter.items())
    ]
    return rows


def generate_hard_instances(
    *,
    target_count: int = DEFAULT_TARGET_COUNT,
    seed: int = DEFAULT_SEED,
    primary_model: str = FLASH_MODEL,
    escalate_model: str = PRO_MODEL,
    allow_pro_retry: bool = True,
    reserved_families: set[str] | None = None,
    max_attempts_factor: float = 2.5,
    dimension_quotas: Mapping[str, int] | None = None,
    progress_callback: Callable[[int, int, GenerationRecord], None] | None = None,
    family_prefix: str = FAMILY_PREFIX,
    task_id_prefix: str = TASK_ID_PREFIX,
    split: TaskSplit = "train",
) -> GenerationBatchResult:
    """Generate up to ``target_count`` accepted hard tasks.

    ``family_prefix`` / ``task_id_prefix`` / ``split`` control the namespace.
    For hard-val (T6) pass the hard-val constants so the generated tasks carry
    a distinct family namespace and split label.
    """

    reserved = set(reserved_families or ())
    # Over-generate recipes so rejects can be replaced.
    recipe_count = int(target_count * max_attempts_factor)
    specs = expand_specs(
        target_count=recipe_count,
        seed=seed,
        dimension_quotas=dimension_quotas,
        family_prefix=family_prefix,
        task_id_prefix=task_id_prefix,
        split=split,
    )

    accepted: list[CanonicalTask] = []
    records: list[GenerationRecord] = []
    reject_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    dimension_counts: Counter[str] = Counter()
    used_families = set(reserved)

    for idx, spec in enumerate(specs):
        if len(accepted) >= target_count:
            break
        # Skip family already reserved or accepted.
        if spec.family_id in used_families:
            rec = GenerationRecord(
                task_id=spec.task_id,
                family_id=spec.family_id,
                dimension=spec.dimension,
                task_type=spec.task_type,
                expected_terminal_action=None,
                flow_variant=None,
                concept_id=spec.concept_id,
                recovery_code=spec.recovery_code,
                accepted=False,
                model=None,
                reject_reason="family_collision",
            )
            records.append(rec)
            reject_counts["family_collision"] += 1
            continue

        task, rec = build_hard_instance(
            spec,
            primary_model=primary_model,
            escalate_model=escalate_model,
            allow_pro_retry=allow_pro_retry,
            occupied_families=used_families,
        )
        records.append(rec)
        if progress_callback is not None:
            progress_callback(idx + 1, len(specs), rec)
        if task is None or not rec.accepted:
            reason = rec.reject_reason or "unknown"
            # Collapse long exception messages into a short bucket.
            bucket = reason.split(":", 1)[0]
            reject_counts[bucket] += 1
            continue
        used_families.add(str(task.metadata.family_id))
        accepted.append(task)
        model_counts[rec.model or "unknown"] += 1
        dimension_counts[rec.dimension] += 1

    family_disjoint = assert_family_disjoint(accepted, reserved)
    count_table = build_count_table(records)
    quality_report = {
        "accepted": len(accepted),
        "attempted": len(records),
        "reject_counts": dict(reject_counts),
        "model_counts": dict(model_counts),
        "dimension_counts": dict(dimension_counts),
        "fallback_used_accepted": sum(1 for r in records if r.accepted and r.fallback_used),
        "pro_used": model_counts.get(escalate_model, 0),
        "flash_used": model_counts.get(primary_model, 0),
        "quality_flag_histogram": dict(
            Counter(flag for r in records if r.accepted for flag in r.quality_flags)
        ),
    }
    return GenerationBatchResult(
        accepted=accepted,
        records=records,
        reject_counts=reject_counts,
        model_counts=model_counts,
        dimension_counts=dimension_counts,
        count_table=count_table,
        family_disjoint=family_disjoint,
        quality_report=quality_report,
    )


def task_to_jsonable(task: CanonicalTask) -> dict[str, Any]:
    """Serialize a CanonicalTask to a plain JSON-compatible dict."""

    payload: dict[str, Any] = task.model_dump(mode="json")
    return payload


def write_batch_artifacts(
    result: GenerationBatchResult,
    output_dir: Path,
    *,
    seed: int,
    primary_model: str,
    escalate_model: str,
    family_prefix: str = FAMILY_PREFIX,
    task_id_prefix: str = TASK_ID_PREFIX,
    split: TaskSplit = "train",
    tasks_filename: str = "hard_tasks_v1.jsonl",
) -> dict[str, Path]:
    """Persist tasks, generation manifest, count table, and reject report.

    ``family_prefix`` / ``task_id_prefix`` / ``split`` / ``tasks_filename``
    allow the hard-val slice (T6) to write to a distinct file while reusing
    the same artifact layout as T5 hard train.
    """

    output_dir.mkdir(parents=True, exist_ok=True)
    tasks_path = output_dir / tasks_filename
    manifest_path = output_dir / "generation_manifest.jsonl"
    count_path = output_dir / "count_table.json"
    reject_path = output_dir / "reject_report.json"
    summary_path = output_dir / "generation_summary.json"

    with tasks_path.open("w", encoding="utf-8") as fh:
        for task in result.accepted:
            fh.write(json.dumps(task_to_jsonable(task), ensure_ascii=False) + "\n")

    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in result.records:
            fh.write(
                json.dumps(
                    {
                        "task_id": rec.task_id,
                        "family_id": rec.family_id,
                        "synthesis_dimension": rec.dimension,
                        "task_type": rec.task_type,
                        "expected_terminal_action": rec.expected_terminal_action,
                        "flow_variant": rec.flow_variant,
                        "concept_id": rec.concept_id,
                        "recovery_code": rec.recovery_code,
                        "accepted": rec.accepted,
                        "model": rec.model,
                        "opening_source": rec.opening_source,
                        "fallback_used": rec.fallback_used,
                        "quality_flags": rec.quality_flags,
                        "reject_reason": rec.reject_reason,
                        "synthesis_stage": SYNTHESIS_STAGE,
                        "seed": seed,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    count_path.write_text(
        json.dumps(result.count_table, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    reject_path.write_text(
        json.dumps(
            {
                "reject_counts": dict(result.reject_counts),
                "rejected_rows": [
                    {
                        "task_id": r.task_id,
                        "dimension": r.dimension,
                        "task_type": r.task_type,
                        "reason": r.reject_reason,
                    }
                    for r in result.records
                    if not r.accepted
                ],
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "synthesis_stage": SYNTHESIS_STAGE,
        "seed": seed,
        "primary_model": primary_model,
        "escalate_model": escalate_model,
        "family_prefix": family_prefix,
        "task_id_prefix": task_id_prefix,
        "split": split,
        "accepted_count": len(result.accepted),
        "attempted_count": len(result.records),
        "quality_report": result.quality_report,
        "family_disjoint": result.family_disjoint,
        "count_table": result.count_table,
    }
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "tasks": tasks_path,
        "manifest": manifest_path,
        "count_table": count_path,
        "reject_report": reject_path,
        "summary": summary_path,
    }


def load_hard_train_families(manifest_path: Path) -> set[str]:
    """Load accepted family_id set from a T5 hard-train generation manifest.

    Used by the hard-val generator (T6) to ensure hard-val families are
    disjoint from T5 hard train families in addition to old val / eval_holdout.
    """

    families: set[str] = set()
    if not manifest_path.is_file():
        return families
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not row.get("accepted"):
            continue
        fam = row.get("family_id")
        if isinstance(fam, str) and fam:
            families.add(fam)
    return families


def revalidate_all(tasks: Iterable[CanonicalTask]) -> None:
    """Re-run acceptance gates on an in-memory batch."""

    for task in tasks:
        validate_task_instance(task)
        # Re-execute golden chain by regenerating final state and comparing.
        regenerated = generate_golden_final_state(task)
        if task.golden_final_state is None:
            raise AssertionError(f"{task.task_id}: missing golden_final_state")
        left = json.dumps(task.golden_final_state.model_dump(), sort_keys=True)
        right = json.dumps(regenerated.model_dump(), sort_keys=True)
        if left != right:
            raise AssertionError(f"{task.task_id}: golden_final_state not reproducible")


__all__ = [
    "DEFAULT_DIMENSION_QUOTAS",
    "DEFAULT_SEED",
    "DEFAULT_TARGET_COUNT",
    "FAMILY_PREFIX",
    "FLASH_MODEL",
    "HARD_VAL_DEFAULT_SEED",
    "HARD_VAL_DEFAULT_TARGET_COUNT",
    "HARD_VAL_FAMILY_PREFIX",
    "HARD_VAL_SPLIT",
    "HARD_VAL_TASK_ID_PREFIX",
    "PRO_MODEL",
    "SYNTHESIS_DIMENSIONS",
    "SYNTHESIS_STAGE",
    "TASK_ID_PREFIX",
    "GenerationBatchResult",
    "GenerationRecord",
    "HardSpec",
    "assert_family_disjoint",
    "build_count_table",
    "build_hard_instance",
    "concept_template_prefix",
    "expand_specs",
    "generate_hard_instances",
    "load_hard_train_families",
    "load_reserved_families",
    "opening_quality_flags",
    "resolve_stream1_dataset_root",
    "revalidate_all",
    "task_to_jsonable",
    "write_batch_artifacts",
]
