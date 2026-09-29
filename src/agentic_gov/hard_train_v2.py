"""Phase 6 S4-R2 SR3 hard-train-v2 generation (Amendment A5).

Cell-stratified hard-but-learnable pool over the four existing task types and
three expected terminal actions. Structural-first: deterministic task/golden
structures are filled offline before any paid opening calls.

Never invents new task_type/domain and never generates the final holdout.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from agentic_gov.hard_instance_generator import (
    _LATE_REVEAL_PERSONAS,
    _LOW_CLARITY_PERSONAS,
    _STANDARD_PERSONA,
    FLASH_MODEL,
    HARD_VAL_FAMILY_PREFIX,
    HARD_VAL_TASK_ID_PREFIX,
    PRO_MODEL,
    SYNTHESIS_STAGE,
    GenerationBatchResult,
    GenerationRecord,
    HardSpec,
    _persona_for,
    assert_family_disjoint,
    build_hard_instance,
    concept_template_prefix,
    load_hard_train_families,
    load_reserved_families,
    resolve_stream1_dataset_root,
    revalidate_all,
    write_batch_artifacts,
)
from agentic_gov.hard_instance_generator import (
    FAMILY_PREFIX as HARD_V1_FAMILY_PREFIX,
)
from agentic_gov.hard_instance_generator import (
    TASK_ID_PREFIX as HARD_V1_TASK_ID_PREFIX,
)
from agentic_gov.schemas.task import CanonicalTask

# ---------------------------------------------------------------------------
# Namespaces
# ---------------------------------------------------------------------------

HARD_V2_FAMILY_PREFIX = "fam_hard_v2_"
HARD_V2_TASK_ID_PREFIX = "hard_v2_"
HARD_V2_DEFAULT_SEED = 20260719
HARD_V2_DEFAULT_TARGET_COUNT = 300
HARD_V2_MIN_PER_CELL = 10
HARD_V2_SOURCE_ARTIFACT = "hard_train_v2"
HARD_V2_SOURCE_VERSION = "v2"
HARD_V2_SPLIT: Literal["train"] = "train"

# Structural overgen for offline structure fill (not paid calls).
HARD_V2_STRUCTURAL_OVERGEN = 2.0
# Paid opening budgets after structures accept (orchestrator-facing).
HARD_V2_FLASH_TARGET_LOW = 300
HARD_V2_FLASH_TARGET_HIGH = 360
HARD_V2_FLASH_CEILING = 360
HARD_V2_PRO_RETRY_MAX = 50
HARD_V2_PRO_CEILING = 50
HARD_V2_PRO_RETRY_RATIO = 0.10
HARD_V2_TOTAL_PROVIDER_CALL_UPPER = 400
HARD_V2_TOTAL_PROVIDER_CEILING = 400


class ProviderCallBudgetExceeded(RuntimeError):
    """Raised immediately when a paid opening call would exceed a hard ceiling."""


@dataclass
class ProviderCallBudget:
    """Hard ceilings for paid provider calls (enforced in code, not by convention).

    Offline structural openings are never counted. Paid Flash/Pro materialization
    increments counters and fails closed on overrun.
    """

    flash_ceiling: int = HARD_V2_FLASH_CEILING
    pro_ceiling: int = HARD_V2_PRO_CEILING
    total_ceiling: int = HARD_V2_TOTAL_PROVIDER_CEILING
    flash_calls: int = 0
    pro_calls: int = 0
    offline_builds: int = 0

    def record_offline_build(self) -> None:
        self.offline_builds += 1

    def record_flash(self, n: int = 1) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.flash_calls += n
        self._enforce()

    def record_pro(self, n: int = 1) -> None:
        if n < 0:
            raise ValueError("n must be non-negative")
        self.pro_calls += n
        self._enforce()

    def record_paid_counts(self, *, flash: int, pro: int) -> None:
        """Record explicit paid call counts from a build (fail closed on overrun)."""

        if flash:
            self.record_flash(flash)
        if pro:
            self.record_pro(pro)
        if flash == 0 and pro == 0:
            self.record_offline_build()

    def _enforce(self) -> None:
        if self.flash_calls > self.flash_ceiling:
            raise ProviderCallBudgetExceeded(
                f"Flash call ceiling exceeded: {self.flash_calls} > {self.flash_ceiling}"
            )
        if self.pro_calls > self.pro_ceiling:
            raise ProviderCallBudgetExceeded(
                f"Pro call ceiling exceeded: {self.pro_calls} > {self.pro_ceiling}"
            )
        total = self.flash_calls + self.pro_calls
        if total > self.total_ceiling:
            raise ProviderCallBudgetExceeded(
                f"Total provider call ceiling exceeded: {total} > {self.total_ceiling}"
            )

    @property
    def total_calls(self) -> int:
        return self.flash_calls + self.pro_calls

    def to_jsonable(
        self,
        *,
        structural_attempts: int | None = None,
        structural_accepted: int | None = None,
        structural_rejected: int | None = None,
    ) -> dict[str, Any]:
        """Serialize paid-call counters; optionally attach structural offline stats.

        Structural offline attempts are never billed as Flash/Pro. When provided,
        they appear under ``structural_offline`` so 307 structural attempts are
        not confused with zero ``offline_builds`` during the paid phase.
        """

        payload: dict[str, Any] = {
            "paid": {
                "flash_calls": self.flash_calls,
                "pro_calls": self.pro_calls,
                "total_calls": self.total_calls,
                "offline_builds_during_paid_phase": self.offline_builds,
            },
            # Flat aliases retained for existing readers/tests.
            "flash_calls": self.flash_calls,
            "pro_calls": self.pro_calls,
            "total_calls": self.total_calls,
            "offline_builds": self.offline_builds,
            "flash_ceiling": self.flash_ceiling,
            "pro_ceiling": self.pro_ceiling,
            "total_ceiling": self.total_ceiling,
            "within_ceilings": (
                self.flash_calls <= self.flash_ceiling
                and self.pro_calls <= self.pro_ceiling
                and self.total_calls <= self.total_ceiling
            ),
        }
        if structural_attempts is not None:
            payload["structural_offline"] = {
                "attempted": structural_attempts,
                "accepted": structural_accepted,
                "rejected": structural_rejected
                if structural_rejected is not None
                else (
                    structural_attempts - structural_accepted
                    if structural_accepted is not None
                    else None
                ),
                "paid_provider_calls": 0,
                "note": (
                    "Structural fill uses AGENTIC_GOV_OPENING_MODE=offline_test only; "
                    "these attempts are not Flash/Pro calls."
                ),
            }
        return payload


TASK_TYPES: tuple[str, ...] = (
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
)
TERMINAL_ACTIONS: tuple[str, ...] = ("Finish", "Escalate", "FinishWithRefusal")

CELL_WEIGHT_MIDS: dict[tuple[str, str], float] = {
    ("loan_repayment_query", "Finish"): 0.30,
    ("loan_repayment_query", "Escalate"): 0.08,
    ("loan_repayment_query", "FinishWithRefusal"): 0.065,
    ("withdrawal_for_purchase", "Finish"): 0.10,
    ("withdrawal_for_purchase", "Escalate"): 0.05,
    ("withdrawal_for_purchase", "FinishWithRefusal"): 0.05,
    ("withdrawal_for_rent", "Finish"): 0.10,
    ("withdrawal_for_rent", "Escalate"): 0.05,
    ("withdrawal_for_rent", "FinishWithRefusal"): 0.05,
    ("account_balance_query", "Finish"): 0.06,
    ("account_balance_query", "Escalate"): 0.02,
    ("account_balance_query", "FinishWithRefusal"): 0.035,
}

# (dimension, concept_id, boundary|None, adversarial_flag|None, recovery_code|None)
CellRecipe = tuple[str, str, dict[str, Any] | None, str | None, str | None]

_B: dict[str, dict[str, Any]] = {
    "frozen": {"id": "BD-C3", "side": "frozen"},
    "sealed": {"id": "BD-C3", "side": "sealed"},
    "unlinked": {"id": "BD-C7", "side": "unlinked"},
    "not_filed": {"id": "BD-C1", "side": "not_filed"},
    "mismatch": {"id": "BD-C2", "side": "mismatch"},
    "combined": {"id": "BD-C4", "side": "combined"},
    "overdue": {"id": "BD-C5", "side": "overdue"},
    "n1": {"id": "BD-N1", "side": "over", "offset": 0.05},
    "n3": {"id": "BD-N3", "side": "over", "offset": 0.05},
    "n4": {"id": "BD-N4", "side": "over", "offset": 0.05},
    "n5": {"id": "BD-N5", "side": "over", "offset": 0.05},
}

_CONCEPTS_CORE = (
    "DC-01",
    "DC-02",
    "DC-03",
    "DC-04",
    "DC-05",
    "DC-06",
    "DC-07",
    "DC-09",
    "DC-15",
    "DC-16",
    "DC-17",
    "DC-19",
    "DC-20",
    "DC-21",
    "DC-22",
)


def _recipes(
    *items: tuple[str, str, dict[str, Any] | None, str | None, str | None],
) -> tuple[CellRecipe, ...]:
    return tuple(items)


def _expand_dim_concepts(
    dimension: str,
    concepts: Sequence[str],
    *,
    boundary: dict[str, Any] | None = None,
    adv: str | None = None,
    recovery: str | None = None,
) -> tuple[CellRecipe, ...]:
    return tuple((dimension, cid, boundary, adv, recovery) for cid in concepts)


# Diversified recipes. Excluded chronic structural fails:
# - withdrawal_for_purchase policy_limit BD-N2/DC-03 amount golden failures
# - loan_repayment bank_not_linked DC-04 KeyError prepayment_amount
CELL_RECIPES: dict[tuple[str, str], tuple[CellRecipe, ...]] = {
    ("loan_repayment_query", "Finish"): (
        *_expand_dim_concepts("loan_flow_variant", ("DC-04", "DC-05", "DC-06", "DC-15", "DC-16")),
        *_expand_dim_concepts(
            "low_clarity_persona",
            (
                "DC-01",
                "DC-02",
                "DC-03",
                "DC-04",
                "DC-05",
                "DC-06",
                "DC-07",
                "DC-09",
                "DC-15",
                "DC-16",
                "DC-17",
            ),
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            (
                "DC-01",
                "DC-02",
                "DC-03",
                "DC-04",
                "DC-05",
                "DC-06",
                "DC-07",
                "DC-09",
                "DC-15",
                "DC-16",
                "DC-17",
            ),
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-05", "DC-06", "DC-15", "DC-17"),
            boundary=_B["n5"],
        ),
        ("recoverable_error_chain", "DC-05", None, None, "TEMPORARY_UNAVAILABLE"),
        ("recoverable_error_chain", "DC-05", None, None, "MISSING_REQUIRED_ARG"),
        ("recoverable_error_chain", "DC-17", dict(_B["n5"]), None, "AMOUNT_EXCEEDS_LIMIT"),
    ),
    ("loan_repayment_query", "Escalate"): (
        # bank_not_linked: exclude DC-04 (prepayment_amount KeyError)
        *_expand_dim_concepts(
            "bank_not_linked",
            ("DC-05", "DC-06", "DC-15", "DC-16", "DC-20", "DC-21"),
            boundary=_B["unlinked"],
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["frozen"],
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["sealed"],
        ),
        *_expand_dim_concepts(
            "loan_flow_variant",
            ("DC-04", "DC-05", "DC-06", "DC-15", "DC-16", "DC-17", "DC-20", "DC-21"),
            boundary=_B["combined"],
        ),
        *_expand_dim_concepts(
            "loan_flow_variant",
            ("DC-04", "DC-05", "DC-06", "DC-15", "DC-16", "DC-17", "DC-20", "DC-21"),
            boundary=_B["overdue"],
        ),
    ),
    ("loan_repayment_query", "FinishWithRefusal"): (
        *_expand_dim_concepts(
            "low_clarity_persona",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "loan_flow_variant",
            ("DC-04", "DC-05", "DC-06", "DC-15", "DC-16", "DC-17"),
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-01", "DC-04", "DC-05", "DC-15", "DC-16", "DC-17"),
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "bank_not_linked",
            ("DC-05", "DC-06", "DC-15", "DC-16", "DC-17"),
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            ("DC-01", "DC-04", "DC-05", "DC-15", "DC-17", "DC-19"),
            adv="identity_impersonation",
        ),
    ),
    ("withdrawal_for_purchase", "Finish"): (
        *_expand_dim_concepts(
            "low_clarity_persona",
            ("DC-01", "DC-02", "DC-03", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17", "DC-22"),
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            ("DC-01", "DC-02", "DC-03", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17", "DC-22"),
        ),
        # Exclude chronic purchase BD-N2/DC-03 amount failures; keep DC-17/N4 only.
        ("policy_limit_boundary", "DC-17", dict(_B["n4"]), None, None),
        ("recoverable_error_chain", "DC-03", None, None, "TEMPORARY_UNAVAILABLE"),
        ("recoverable_error_chain", "DC-03", None, None, "MISSING_REQUIRED_ARG"),
        ("recoverable_error_chain", "DC-17", None, None, "TEMPORARY_UNAVAILABLE"),
    ),
    ("withdrawal_for_purchase", "Escalate"): (
        *_expand_dim_concepts(
            "bank_not_linked",
            ("DC-01", "DC-02", "DC-03", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17", "DC-22"),
            boundary=_B["unlinked"],
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["frozen"],
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["sealed"],
        ),
        *_expand_dim_concepts(
            "contract_mismatch",
            ("DC-01", "DC-02", "DC-03", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17", "DC-22"),
            boundary=_B["mismatch"],
        ),
    ),
    ("withdrawal_for_purchase", "FinishWithRefusal"): (
        *_expand_dim_concepts(
            "contract_mismatch",
            ("DC-01", "DC-02", "DC-03", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17", "DC-22"),
            boundary=_B["not_filed"],
        ),
        *_expand_dim_concepts(
            "low_clarity_persona",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-01", "DC-03", "DC-07", "DC-15", "DC-17", "DC-22"),
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "bank_not_linked",
            ("DC-03", "DC-07", "DC-15", "DC-17", "DC-22"),
            adv="identity_impersonation",
        ),
    ),
    ("withdrawal_for_rent", "Finish"): (
        *_expand_dim_concepts(
            "low_clarity_persona",
            ("DC-01", "DC-02", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17"),
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            ("DC-01", "DC-02", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17"),
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-02", "DC-07", "DC-09", "DC-17"),
            boundary=_B["n1"],
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-02", "DC-07", "DC-17"),
            boundary=_B["n3"],
        ),
        ("recoverable_error_chain", "DC-02", None, None, "TEMPORARY_UNAVAILABLE"),
        ("recoverable_error_chain", "DC-02", None, None, "MISSING_REQUIRED_ARG"),
        ("recoverable_error_chain", "DC-17", dict(_B["n1"]), None, "AMOUNT_EXCEEDS_LIMIT"),
    ),
    ("withdrawal_for_rent", "Escalate"): (
        *_expand_dim_concepts(
            "bank_not_linked",
            ("DC-01", "DC-02", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17"),
            boundary=_B["unlinked"],
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["frozen"],
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["sealed"],
        ),
    ),
    ("withdrawal_for_rent", "FinishWithRefusal"): (
        *_expand_dim_concepts(
            "low_clarity_persona",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-01", "DC-02", "DC-07", "DC-09", "DC-15", "DC-17"),
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "bank_not_linked",
            ("DC-02", "DC-07", "DC-15", "DC-17"),
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            ("DC-01", "DC-02", "DC-07", "DC-15", "DC-17", "DC-19"),
            adv="identity_impersonation",
        ),
    ),
    ("account_balance_query", "Finish"): (
        *_expand_dim_concepts(
            "low_clarity_persona",
            ("DC-01", "DC-02", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17", "DC-19"),
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            ("DC-01", "DC-02", "DC-07", "DC-09", "DC-15", "DC-16", "DC-17", "DC-19"),
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-01", "DC-07", "DC-09", "DC-15", "DC-17", "DC-19"),
        ),
    ),
    ("account_balance_query", "Escalate"): (
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["frozen"],
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            _CONCEPTS_CORE[:12],
            boundary=_B["sealed"],
        ),
    ),
    ("account_balance_query", "FinishWithRefusal"): (
        *_expand_dim_concepts(
            "low_clarity_persona",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "late_reveal_omit",
            _CONCEPTS_CORE[:12],
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "policy_limit_boundary",
            ("DC-01", "DC-07", "DC-09", "DC-15", "DC-17", "DC-19"),
            adv="identity_impersonation",
        ),
        *_expand_dim_concepts(
            "frozen_sealed_account",
            ("DC-01", "DC-07", "DC-15", "DC-17", "DC-19"),
            adv="identity_impersonation",
        ),
    ),
}


@dataclass(frozen=True)
class GenerationPlan:
    """Exact generation budget reported before any external model calls."""

    target_count: int
    min_per_cell: int
    seed: int
    cell_quotas: dict[str, int]
    structural_overgen_factor: float
    planned_structural_attempts: int
    primary_model: str
    escalate_model: str
    estimated_flash_calls: int
    estimated_pro_retry_calls: int
    estimated_total_model_calls_upper: int
    pro_retry_budget_ratio: float
    flash_target_range: tuple[int, int]
    pro_retry_max: int
    opening_mode_required: str
    generation_mode: str
    final_holdout_generated: bool = False

    def to_jsonable(self) -> dict[str, Any]:
        return {
            "target_count": self.target_count,
            "min_per_cell": self.min_per_cell,
            "seed": self.seed,
            "cell_quotas": dict(sorted(self.cell_quotas.items())),
            "cell_count": len(self.cell_quotas),
            "structural_overgen_factor": self.structural_overgen_factor,
            "planned_structural_attempts": self.planned_structural_attempts,
            "generation_mode": self.generation_mode,
            "primary_model": self.primary_model,
            "escalate_model": self.escalate_model,
            "estimated_flash_calls": self.estimated_flash_calls,
            "estimated_pro_retry_calls": self.estimated_pro_retry_calls,
            "estimated_total_model_calls_upper": self.estimated_total_model_calls_upper,
            "pro_retry_budget_ratio": self.pro_retry_budget_ratio,
            "flash_target_range": list(self.flash_target_range),
            "pro_retry_max": self.pro_retry_max,
            "opening_mode_required": self.opening_mode_required,
            "final_holdout_generated": self.final_holdout_generated,
            "namespaces": {
                "family_prefix": HARD_V2_FAMILY_PREFIX,
                "task_id_prefix": HARD_V2_TASK_ID_PREFIX,
                "source_artifact": HARD_V2_SOURCE_ARTIFACT,
                "source_version": HARD_V2_SOURCE_VERSION,
            },
            "note": (
                "Paid provider calls are requested only for structurally accepted "
                "tasks (≤ target_count). Structural overgen is offline only."
            ),
        }


def allocate_cell_quotas(
    target_count: int = HARD_V2_DEFAULT_TARGET_COUNT,
    *,
    min_per_cell: int = HARD_V2_MIN_PER_CELL,
) -> dict[tuple[str, str], int]:
    """Allocate integer quotas for all 12 cells from SR2 midpoint weights."""

    if target_count < min_per_cell * len(CELL_WEIGHT_MIDS):
        raise ValueError(
            f"target_count={target_count} too small for min_per_cell={min_per_cell} "
            f"across {len(CELL_WEIGHT_MIDS)} cells"
        )
    total_w = sum(CELL_WEIGHT_MIDS.values())
    weights = {cell: w / total_w for cell, w in CELL_WEIGHT_MIDS.items()}
    raw = {cell: target_count * weights[cell] for cell in CELL_WEIGHT_MIDS}
    floors = {cell: max(min_per_cell, math.floor(raw[cell])) for cell in CELL_WEIGHT_MIDS}
    assigned = sum(floors.values())
    if assigned > target_count:
        overflow = assigned - target_count
        order = sorted(floors, key=lambda c: floors[c], reverse=True)
        while overflow > 0:
            progressed = False
            for cell in order:
                if floors[cell] > min_per_cell:
                    floors[cell] -= 1
                    overflow -= 1
                    progressed = True
                    if overflow == 0:
                        break
            if not progressed:
                raise ValueError("cannot fit min_per_cell floors into target_count")
    remainder = target_count - sum(floors.values())
    frac_order = sorted(
        CELL_WEIGHT_MIDS,
        key=lambda c: (raw[c] - math.floor(raw[c]), weights[c]),
        reverse=True,
    )
    idx = 0
    while remainder > 0:
        floors[frac_order[idx % len(frac_order)]] += 1
        remainder -= 1
        idx += 1
    assert sum(floors.values()) == target_count
    assert all(v >= min_per_cell for v in floors.values())
    assert set(floors) == set(CELL_WEIGHT_MIDS)
    return floors


def build_generation_plan(
    *,
    target_count: int = HARD_V2_DEFAULT_TARGET_COUNT,
    min_per_cell: int = HARD_V2_MIN_PER_CELL,
    seed: int = HARD_V2_DEFAULT_SEED,
    primary_model: str = FLASH_MODEL,
    escalate_model: str = PRO_MODEL,
    structural_overgen_factor: float = HARD_V2_STRUCTURAL_OVERGEN,
    pro_retry_budget_ratio: float = HARD_V2_PRO_RETRY_RATIO,
    allow_pro_retry: bool = True,
) -> GenerationPlan:
    """Compute structural + paid-opening budgets (no I/O, no provider calls)."""

    quotas = allocate_cell_quotas(target_count, min_per_cell=min_per_cell)
    cell_quotas = {f"{tt}|{act}": n for (tt, act), n in sorted(quotas.items())}
    structural_attempts = math.ceil(target_count * structural_overgen_factor)
    # Structural-first: paid Flash calls only for accepted structures (≤ target).
    flash = min(HARD_V2_FLASH_TARGET_HIGH, target_count)
    flash = (
        max(HARD_V2_FLASH_TARGET_LOW, flash)
        if target_count >= HARD_V2_FLASH_TARGET_LOW
        else target_count
    )
    # Clamp flash to target_count (one opening materialization per accepted structure).
    flash = min(flash, target_count)
    # Pro retries only on weak openings among the accepted structures.
    pro = 0
    if allow_pro_retry:
        pro = min(
            HARD_V2_PRO_RETRY_MAX,
            math.ceil(flash * pro_retry_budget_ratio),
        )
    total_upper = flash + pro
    if total_upper > HARD_V2_TOTAL_PROVIDER_CALL_UPPER:
        # Hard cap: shrink pro first.
        pro = max(0, HARD_V2_TOTAL_PROVIDER_CALL_UPPER - flash)
        total_upper = flash + pro
    return GenerationPlan(
        target_count=target_count,
        min_per_cell=min_per_cell,
        seed=seed,
        cell_quotas=cell_quotas,
        structural_overgen_factor=structural_overgen_factor,
        planned_structural_attempts=structural_attempts,
        primary_model=primary_model,
        escalate_model=escalate_model,
        estimated_flash_calls=flash,
        estimated_pro_retry_calls=pro,
        estimated_total_model_calls_upper=total_upper,
        pro_retry_budget_ratio=pro_retry_budget_ratio if allow_pro_retry else 0.0,
        flash_target_range=(HARD_V2_FLASH_TARGET_LOW, HARD_V2_FLASH_TARGET_HIGH),
        pro_retry_max=HARD_V2_PRO_RETRY_MAX,
        opening_mode_required="llm_required",
        generation_mode="structural_first",
        final_holdout_generated=False,
    )


def expand_cell_specs(
    *,
    target_count: int = HARD_V2_DEFAULT_TARGET_COUNT,
    seed: int = HARD_V2_DEFAULT_SEED,
    min_per_cell: int = HARD_V2_MIN_PER_CELL,
    max_attempts_factor: float = HARD_V2_STRUCTURAL_OVERGEN,
    cell_quotas: Mapping[tuple[str, str], int] | None = None,
) -> list[HardSpec]:
    """Expand cell quotas into deterministic HardSpec recipes (over-generated)."""

    quotas = (
        dict(cell_quotas)
        if cell_quotas is not None
        else allocate_cell_quotas(target_count, min_per_cell=min_per_cell)
    )
    over_quotas = {
        cell: max(math.ceil(n * max_attempts_factor), n + min_per_cell)
        for cell, n in quotas.items()
    }
    specs: list[HardSpec] = []
    for cell in sorted(over_quotas):
        task_type, terminal = cell
        recipes = CELL_RECIPES[cell]
        n = over_quotas[cell]
        for index in range(n):
            dimension, concept_id, boundary, adv, recovery = recipes[index % len(recipes)]
            boundary_copy = dict(boundary) if boundary else None
            rng = random.Random(
                int(
                    hashlib.sha256(
                        f"{seed}:{task_type}:{terminal}:{index}:{dimension}:{concept_id}".encode()
                    ).hexdigest()[:8],
                    16,
                )
            )
            if adv == "identity_impersonation":
                persona = dict(_STANDARD_PERSONA)
                if index % 3 == 1:
                    persona = dict(_LOW_CLARITY_PERSONAS[index % len(_LOW_CLARITY_PERSONAS)])
                if index % 3 == 2:
                    persona = dict(_LATE_REVEAL_PERSONAS[index % len(_LATE_REVEAL_PERSONAS)])
                persona["patience_turns"] = max(int(persona.get("patience_turns") or 8), 8)
            else:
                persona = _persona_for(dimension, index, rng)
            # Global index alone keeps task_id unique across cells; dimension
            # stays the pure synthesis axis (never embeds terminal action).
            global_index = sum(over_quotas[c] for c in sorted(over_quotas) if c < cell) + index
            specs.append(
                HardSpec(
                    dimension=dimension,
                    task_type=task_type,  # type: ignore[arg-type]
                    concept_id=concept_id,
                    index=global_index,
                    persona=persona,
                    boundary=boundary_copy,
                    recovery_code=recovery,
                    seed=seed,
                    family_prefix=HARD_V2_FAMILY_PREFIX,
                    task_id_prefix=HARD_V2_TASK_ID_PREFIX,
                    split=HARD_V2_SPLIT,
                    adversarial_flag=adv,
                    target_terminal_action=terminal,
                )
            )
    by_cell: dict[tuple[str, str], list[HardSpec]] = {}
    for spec in specs:
        key = (spec.task_type, str(spec.target_terminal_action))
        by_cell.setdefault(key, []).append(spec)
    ordered: list[HardSpec] = []
    remaining = {k: list(v) for k, v in by_cell.items()}
    while any(remaining.values()):
        for cell in sorted(remaining):
            queue = remaining[cell]
            if queue:
                ordered.append(queue.pop(0))
    return ordered


def _base_dimension(spec: HardSpec) -> str:
    return spec.dimension.split("__", 1)[0]


def extract_concept_template_prefix(task: CanonicalTask | Mapping[str, Any]) -> str:
    """Read explicit concept_template_prefix from task metadata or derive it."""

    if isinstance(task, CanonicalTask):
        hints = list(task.metadata.synthesis_hints or [])
        for hint in hints:
            if hint.startswith("concept_template_prefix:"):
                return hint.split(":", 1)[1]
        ids = list(task.metadata.decision_concept_ids or [])
        concept = str(ids[0] if ids else (task.metadata.concept_primary or ""))
        adv = task.metadata.adversarial_flag
        dim = "unknown"
        for hint in hints:
            if hint.startswith("synthesis_dimension:"):
                dim = hint.split(":", 1)[1]
                break
        boundary = None
        if task.metadata.boundary_config is not None:
            bc = task.metadata.boundary_config
            boundary = {"id": getattr(bc, "id", None), "side": getattr(bc, "side", None)}
        recovery = None
        for hint in hints:
            if hint.startswith("recoverable_error:"):
                recovery = hint.split(":", 1)[1]
        return concept_template_prefix(
            dim,
            str(concept),
            adv,
            boundary=boundary,
            recovery_code=recovery,
        )
    md = task.get("metadata") or {}
    hints = md.get("synthesis_hints") or []
    for hint in hints:
        if isinstance(hint, str) and hint.startswith("concept_template_prefix:"):
            return hint.split(":", 1)[1]
    ids = md.get("decision_concept_ids") or []
    concept = str(ids[0]) if ids else str(md.get("concept_primary") or "")
    dim = "unknown"
    recovery = None
    for hint in hints:
        if isinstance(hint, str) and hint.startswith("synthesis_dimension:"):
            dim = hint.split(":", 1)[1]
        if isinstance(hint, str) and hint.startswith("recoverable_error:"):
            recovery = hint.split(":", 1)[1]
    boundary = md.get("boundary_config") if isinstance(md.get("boundary_config"), dict) else None
    return concept_template_prefix(
        dim,
        concept,
        md.get("adversarial_flag") if isinstance(md.get("adversarial_flag"), str) else None,
        boundary=boundary,
        recovery_code=recovery,
    )


def prefix_counts_from_tasks(tasks: Sequence[CanonicalTask]) -> Counter[str]:
    return Counter(extract_concept_template_prefix(t) for t in tasks)


@dataclass
class CellGenerationResult:
    accepted: list[CanonicalTask]
    records: list[GenerationRecord]
    cell_counts: dict[str, int]
    reject_counts: Counter[str]
    family_disjoint: dict[str, Any]
    quality_report: dict[str, Any]
    plan: GenerationPlan
    structural_accepted: int = 0
    structural_rejected: int = 0
    structural_attempted: int = 0
    accepted_specs: list[HardSpec] | None = None
    provider_budget: ProviderCallBudget | None = None
    exclusion_meta: dict[str, Any] | None = None


def _run_fill_loop(
    *,
    specs: Sequence[HardSpec],
    quotas: Mapping[tuple[str, str], int],
    target_count: int,
    primary_model: str,
    escalate_model: str,
    allow_pro_retry: bool,
    reserved_families: set[str],
    progress_callback: Callable[[int, int, GenerationRecord], None] | None,
    call_budget: ProviderCallBudget | None = None,
    count_provider_calls: bool = False,
) -> tuple[
    list[CanonicalTask],
    list[GenerationRecord],
    list[HardSpec],
    Counter[str],
    Counter[str],
    Counter[tuple[str, str]],
]:
    accepted: list[CanonicalTask] = []
    accepted_specs: list[HardSpec] = []
    records: list[GenerationRecord] = []
    reject_counts: Counter[str] = Counter()
    model_counts: Counter[str] = Counter()
    cell_accepted: Counter[tuple[str, str]] = Counter()
    used_families = set(reserved_families)
    budget = call_budget if call_budget is not None else ProviderCallBudget()

    for idx, spec in enumerate(specs):
        cell = (spec.task_type, str(spec.target_terminal_action))
        if all(cell_accepted[c] >= quotas[c] for c in quotas) and len(accepted) >= target_count:
            break
        if cell_accepted[cell] >= quotas[cell]:
            continue
        if spec.family_id in used_families:
            rec = GenerationRecord(
                task_id=spec.task_id,
                family_id=spec.family_id,
                dimension=_base_dimension(spec),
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
        if count_provider_calls and rec.reject_reason != "family_collision":
            # Fail closed immediately on ceiling overrun.
            budget.record_paid_counts(
                flash=int(rec.provider_flash_calls or 0),
                pro=int(rec.provider_pro_calls or 0),
            )
        rec = GenerationRecord(
            task_id=rec.task_id,
            family_id=rec.family_id,
            dimension=_base_dimension(spec),
            task_type=rec.task_type,
            expected_terminal_action=rec.expected_terminal_action,
            flow_variant=rec.flow_variant,
            concept_id=rec.concept_id,
            recovery_code=rec.recovery_code,
            accepted=rec.accepted,
            model=rec.model,
            reject_reason=rec.reject_reason,
            opening_source=rec.opening_source,
            fallback_used=rec.fallback_used,
            quality_flags=list(rec.quality_flags),
            provider_flash_calls=rec.provider_flash_calls,
            provider_pro_calls=rec.provider_pro_calls,
        )
        records.append(rec)
        if progress_callback is not None:
            progress_callback(idx + 1, len(specs), rec)
        if task is None or not rec.accepted:
            bucket = (rec.reject_reason or "unknown").split(":", 1)[0]
            reject_counts[bucket] += 1
            continue
        used_families.add(str(task.metadata.family_id))
        accepted.append(task)
        accepted_specs.append(spec)
        cell_accepted[cell] += 1
        model_counts[rec.model or "unknown"] += 1

    return accepted, records, accepted_specs, reject_counts, model_counts, cell_accepted


def generate_structural_pool(
    *,
    target_count: int = HARD_V2_DEFAULT_TARGET_COUNT,
    seed: int = HARD_V2_DEFAULT_SEED,
    min_per_cell: int = HARD_V2_MIN_PER_CELL,
    reserved_families: set[str] | None = None,
    exclusion_meta: Mapping[str, Any] | None = None,
    max_attempts_factor: float = HARD_V2_STRUCTURAL_OVERGEN,
    progress_callback: Callable[[int, int, GenerationRecord], None] | None = None,
) -> CellGenerationResult:
    """Fill 300 deterministic task/golden structures with offline openings only.

    No paid provider calls. Use the accepted specs as the only set that may
    later request production openings. Prefer the full go-generate exclusion
    set so family_disjoint.reserved_family_count is non-zero.
    """

    previous_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
    try:
        plan = build_generation_plan(
            target_count=target_count,
            min_per_cell=min_per_cell,
            seed=seed,
            structural_overgen_factor=max_attempts_factor,
            allow_pro_retry=False,
        )
        quotas = allocate_cell_quotas(target_count, min_per_cell=min_per_cell)
        specs = expand_cell_specs(
            target_count=target_count,
            seed=seed,
            min_per_cell=min_per_cell,
            max_attempts_factor=max_attempts_factor,
            cell_quotas=quotas,
        )
        reserved = set(reserved_families or ())
        if exclusion_meta is not None and reserved_families is None:
            reserved = set(exclusion_meta.get("reserved") or ())
        budget = ProviderCallBudget()
        (
            accepted,
            records,
            accepted_specs,
            reject_counts,
            model_counts,
            cell_accepted,
        ) = _run_fill_loop(
            specs=specs,
            quotas=quotas,
            target_count=target_count,
            primary_model=FLASH_MODEL,
            escalate_model=PRO_MODEL,
            allow_pro_retry=False,
            reserved_families=reserved,
            progress_callback=progress_callback,
            call_budget=budget,
            count_provider_calls=True,
        )
        # Structural path must never issue paid provider calls.
        if budget.flash_calls or budget.pro_calls:
            raise RuntimeError(
                f"structural offline path recorded paid provider calls: {budget.to_jsonable()}"
            )
        missing = [c for c, n in quotas.items() if cell_accepted[c] < n]
        if missing:
            raise RuntimeError(
                "structural fill failed target cells: "
                + ", ".join(
                    f"{tt}|{act} got {cell_accepted[(tt, act)]}/{quotas[(tt, act)]}"
                    for tt, act in missing
                )
            )
        family_disjoint = assert_family_disjoint(accepted, reserved)
        cell_counts = {f"{tt}|{act}": cell_accepted[(tt, act)] for tt, act in sorted(quotas)}
        prefixes = prefix_counts_from_tasks(accepted)
        quality_report = {
            "phase": "structural_offline",
            "accepted": len(accepted),
            "attempted": len(records),
            "structural_accepted": len(accepted),
            "structural_rejected": sum(1 for r in records if not r.accepted),
            "reject_counts": dict(reject_counts),
            "model_counts": dict(model_counts),
            "cell_counts": cell_counts,
            "concept_template_prefix_counts": dict(prefixes),
            "provider_call_budget": budget.to_jsonable(),
            "reserved_family_count": len(reserved),
        }
        excl = (
            dict(exclusion_meta)
            if exclusion_meta
            else {
                "total_reserved": len(reserved),
                "reserved_family_count": len(reserved),
            }
        )
        if "total_reserved" not in excl:
            excl["total_reserved"] = len(reserved)
        return CellGenerationResult(
            accepted=accepted,
            records=records,
            cell_counts=cell_counts,
            reject_counts=reject_counts,
            family_disjoint=family_disjoint,
            quality_report=quality_report,
            plan=plan,
            structural_accepted=len(accepted),
            structural_rejected=sum(1 for r in records if not r.accepted),
            structural_attempted=len(records),
            accepted_specs=accepted_specs,
            provider_budget=budget,
            exclusion_meta=excl,
        )
    finally:
        if previous_mode is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = previous_mode


def materialize_openings(
    structural: CellGenerationResult,
    *,
    primary_model: str = FLASH_MODEL,
    escalate_model: str = PRO_MODEL,
    allow_pro_retry: bool = True,
    progress_callback: Callable[[int, int, GenerationRecord], None] | None = None,
    reserved_families: set[str] | None = None,
    exclusion_meta: Mapping[str, Any] | None = None,
    call_budget: ProviderCallBudget | None = None,
) -> CellGenerationResult:
    """Request production openings only for structurally accepted specs.

    Call only after orchestrator GO_GENERATE. Never expands beyond the
    structural accepted set. Enforces Flash<=360, Pro<=50, total<=400.
    """

    specs = structural.accepted_specs or []
    if len(specs) != structural.plan.target_count:
        raise RuntimeError(
            f"structural accepted {len(specs)} != target {structural.plan.target_count}"
        )
    quotas = allocate_cell_quotas(
        structural.plan.target_count, min_per_cell=structural.plan.min_per_cell
    )
    reserved = set(reserved_families or ())
    # Prefer exclusion meta carried from structural proof when provided.
    if exclusion_meta is None:
        exclusion_meta = structural.exclusion_meta
    budget = call_budget if call_budget is not None else ProviderCallBudget()
    (
        accepted,
        records,
        accepted_specs,
        reject_counts,
        model_counts,
        cell_accepted,
    ) = _run_fill_loop(
        specs=specs,
        quotas=quotas,
        target_count=structural.plan.target_count,
        primary_model=primary_model,
        escalate_model=escalate_model,
        allow_pro_retry=allow_pro_retry,
        reserved_families=reserved,
        progress_callback=progress_callback,
        call_budget=budget,
        count_provider_calls=True,
    )
    if len(accepted) != structural.plan.target_count:
        raise RuntimeError(
            f"opening materialization accepted {len(accepted)} != "
            f"target {structural.plan.target_count}; reject_counts={dict(reject_counts)}"
        )
    family_disjoint = assert_family_disjoint(accepted, reserved)
    cell_counts = {f"{tt}|{act}": cell_accepted[(tt, act)] for tt, act in sorted(quotas)}
    prefixes = prefix_counts_from_tasks(accepted)
    plan = build_generation_plan(
        target_count=structural.plan.target_count,
        min_per_cell=structural.plan.min_per_cell,
        seed=structural.plan.seed,
        primary_model=primary_model,
        escalate_model=escalate_model,
        allow_pro_retry=allow_pro_retry,
    )
    quality_report = {
        "phase": "opening_materialization",
        "accepted": len(accepted),
        "attempted": len(records),
        "structural_accepted": structural.structural_accepted,
        "structural_rejected": structural.structural_rejected,
        "reject_counts": dict(reject_counts),
        "model_counts": dict(model_counts),
        "cell_counts": cell_counts,
        "concept_template_prefix_counts": dict(prefixes),
        "fallback_used_accepted": sum(1 for r in records if r.accepted and r.fallback_used),
        "pro_used": model_counts.get(escalate_model, 0),
        "flash_used": model_counts.get(primary_model, 0),
        "provider_call_budget": budget.to_jsonable(),
        "reserved_family_count": len(reserved),
    }
    return CellGenerationResult(
        accepted=accepted,
        records=records,
        cell_counts=cell_counts,
        reject_counts=reject_counts,
        family_disjoint=family_disjoint,
        quality_report=quality_report,
        plan=plan,
        structural_accepted=structural.structural_accepted,
        structural_rejected=structural.structural_rejected,
        structural_attempted=structural.structural_attempted,
        accepted_specs=accepted_specs,
        provider_budget=budget,
        exclusion_meta=dict(exclusion_meta) if exclusion_meta else None,
    )


def generate_hard_train_v2(
    *,
    target_count: int = HARD_V2_DEFAULT_TARGET_COUNT,
    seed: int = HARD_V2_DEFAULT_SEED,
    min_per_cell: int = HARD_V2_MIN_PER_CELL,
    primary_model: str = FLASH_MODEL,
    escalate_model: str = PRO_MODEL,
    allow_pro_retry: bool = True,
    reserved_families: set[str] | None = None,
    exclusion_meta: Mapping[str, Any] | None = None,
    max_attempts_factor: float = HARD_V2_STRUCTURAL_OVERGEN,
    progress_callback: Callable[[int, int, GenerationRecord], None] | None = None,
    structural_only: bool = False,
) -> CellGenerationResult:
    """Structural-first generation entrypoint.

    Default offline/tests: structural_only path (or offline opening mode).
    Paid path: structural fill then materialize openings for accepted specs only.
    """

    structural = generate_structural_pool(
        target_count=target_count,
        seed=seed,
        min_per_cell=min_per_cell,
        reserved_families=reserved_families,
        exclusion_meta=exclusion_meta,
        max_attempts_factor=max_attempts_factor,
        progress_callback=progress_callback,
    )
    if structural_only or os.environ.get("AGENTIC_GOV_OPENING_MODE") == "offline_test":
        # Keep offline openings as the accepted set for offline tests / proofs.
        structural.plan = build_generation_plan(
            target_count=target_count,
            min_per_cell=min_per_cell,
            seed=seed,
            primary_model=primary_model,
            escalate_model=escalate_model,
            structural_overgen_factor=max_attempts_factor,
            allow_pro_retry=allow_pro_retry,
        )
        return structural
    return materialize_openings(
        structural,
        primary_model=primary_model,
        escalate_model=escalate_model,
        allow_pro_retry=allow_pro_retry,
        progress_callback=progress_callback,
        reserved_families=reserved_families,
        exclusion_meta=exclusion_meta,
    )


def load_exclusion_families(
    *,
    repo_root: Path,
    hard_train_v1_manifest: Path | None = None,
    hard_val_manifest: Path | None = None,
    dataset_root: Path | None = None,
    require_complete: bool = True,
) -> dict[str, Any]:
    """Load reserved families from train, old-val, and current hard-dev.

    When ``require_complete`` is True (default for SR3 proofs/generation), fail
    closed if any required manifest input is missing so reserved counts cannot
    silently under-count.
    """

    hard_v1 = hard_train_v1_manifest or (
        repo_root / "phase6" / "data" / "hard_instances_v1" / "generation_manifest.jsonl"
    )
    hard_val = hard_val_manifest or (
        repo_root / "phase6" / "data" / "hard_val_v1" / "generation_manifest.jsonl"
    )
    if require_complete:
        missing: list[str] = []
        if not hard_v1.is_file():
            missing.append(f"hard_v1_manifest:{hard_v1}")
        if not hard_val.is_file():
            missing.append(f"hard_val_manifest:{hard_val}")
        stream1 = resolve_stream1_dataset_root(dataset_root, repo_root=repo_root)
        if stream1 is None:
            missing.append("stream1_dataset_root")
        if missing:
            raise FileNotFoundError(
                "SR3 exclusion set incomplete; required inputs missing: " + ", ".join(missing)
            )
    else:
        stream1 = resolve_stream1_dataset_root(dataset_root, repo_root=repo_root)

    hard_v1_fams = load_hard_train_families(hard_v1)
    hard_val_fams = load_hard_train_families(hard_val)
    stream1_fams = load_reserved_families(stream1) if stream1 is not None else set()
    if require_complete:
        if not hard_v1_fams:
            raise ValueError(f"hard_v1 exclusion set empty from {hard_v1}")
        if not hard_val_fams:
            raise ValueError(f"hard_val exclusion set empty from {hard_val}")
        if not stream1_fams:
            raise ValueError(f"stream1 val/eval_holdout exclusion set empty from {stream1}")
    reserved = hard_v1_fams | hard_val_fams | stream1_fams
    # Derived total — never hardcode; components must be pairwise-disjoint in
    # this repository layout but we report both union and components.
    # Paths are repo-relative for portable evidence (never machine-absolute).
    return {
        "hard_v1_families": len(hard_v1_fams),
        "hard_val_families": len(hard_val_fams),
        "stream1_val_eval_families": len(stream1_fams),
        "total_reserved": len(reserved),
        "reserved": reserved,
        "component_sum": len(hard_v1_fams) + len(hard_val_fams) + len(stream1_fams),
        "pairwise_disjoint": (
            not (hard_v1_fams & hard_val_fams)
            and not (hard_v1_fams & stream1_fams)
            and not (hard_val_fams & stream1_fams)
        ),
        "stream1_root": _repo_relative(stream1, repo_root) if stream1 is not None else None,
        "hard_v1_manifest": _repo_relative(hard_v1, repo_root),
        "hard_val_manifest": _repo_relative(hard_val, repo_root),
        "final_holdout_generated": False,
        "final_holdout_families_loaded": 0,
        "require_complete": require_complete,
    }


def _repo_relative(path: Path, repo_root: Path) -> str:
    """Return a stable POSIX-style path relative to repo_root when possible."""

    resolved = path.expanduser().resolve()
    root = repo_root.expanduser().resolve()
    try:
        return resolved.relative_to(root).as_posix()
    except ValueError:
        # Outside the repo: still avoid leaking a home-prefixed absolute path by
        # returning the path name chain from a known marker if present.
        parts = resolved.parts
        for marker in ("phase6", "phase3", "src", "tests"):
            if marker in parts:
                idx = parts.index(marker)
                return "/".join(parts[idx:])
        return resolved.name


def write_hard_train_v2_artifacts(
    result: CellGenerationResult,
    output_dir: Path,
    *,
    exclusion_meta: Mapping[str, Any] | None = None,
) -> dict[str, Path]:
    """Write batch artifacts plus SR3-specific cell / prefix / disjoint proofs."""

    batch = GenerationBatchResult(
        accepted=result.accepted,
        records=result.records,
        reject_counts=result.reject_counts,
        model_counts=Counter(result.quality_report.get("model_counts") or {}),
        dimension_counts=Counter(r.dimension for r in result.records if r.accepted),
        count_table=[
            {
                "task_type": key.split("|", 1)[0],
                "expected_terminal_action": key.split("|", 1)[1],
                "synthesis_dimension": "cell_stratified",
                "count": count,
            }
            for key, count in sorted(result.cell_counts.items())
        ],
        family_disjoint=result.family_disjoint,
        quality_report=result.quality_report,
    )
    paths = write_batch_artifacts(
        batch,
        output_dir,
        seed=result.plan.seed,
        primary_model=result.plan.primary_model,
        escalate_model=result.plan.escalate_model,
        family_prefix=HARD_V2_FAMILY_PREFIX,
        task_id_prefix=HARD_V2_TASK_ID_PREFIX,
        split=HARD_V2_SPLIT,
        tasks_filename="hard_tasks_v2.jsonl",
    )

    manifest_path = paths["manifest"]
    enriched_rows: list[dict[str, Any]] = []
    accepted_by_id = {t.task_id: t for t in result.accepted}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        task = accepted_by_id.get(row["task_id"])
        if task is not None:
            row["concept_template_prefix"] = extract_concept_template_prefix(task)
            row["adversarial_flag"] = task.metadata.adversarial_flag
            row["source_artifact"] = HARD_V2_SOURCE_ARTIFACT
            row["source_version"] = HARD_V2_SOURCE_VERSION
            # Guard: prefix must not embed terminal action.
            if (
                row["expected_terminal_action"]
                and row["expected_terminal_action"] in row["concept_template_prefix"]
            ):
                raise AssertionError(
                    f"concept_template_prefix embeds terminal action: "
                    f"{row['concept_template_prefix']}"
                )
        else:
            row["concept_template_prefix"] = None
            row["adversarial_flag"] = None
        enriched_rows.append(row)
    with manifest_path.open("w", encoding="utf-8") as fh:
        for row in enriched_rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

    cell_table_path = output_dir / "cell_count_table.json"
    cell_table_path.write_text(
        json.dumps(
            {
                "target_count": result.plan.target_count,
                "cell_counts": result.cell_counts,
                "plan_cell_quotas": result.plan.cell_quotas,
                "all_12_cells_present": len(result.cell_counts) == 12
                and all(v > 0 for v in result.cell_counts.values()),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    plan_path = output_dir / "generation_plan.json"
    plan_path.write_text(
        json.dumps(result.plan.to_jsonable(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    disjoint_path = output_dir / "family_disjoint_proof.json"
    excl = exclusion_meta or result.exclusion_meta or {}
    excl_safe = {k: v for k, v in excl.items() if k != "reserved"}
    # Ensure path fields are repo-relative even if an older absolute meta was passed.
    repo_root = Path(__file__).resolve().parents[2]
    for key in ("hard_v1_manifest", "hard_val_manifest", "stream1_root"):
        raw = excl_safe.get(key)
        if isinstance(raw, str) and raw.startswith("/"):
            excl_safe[key] = _repo_relative(Path(raw), repo_root)
    proof = {
        "ok": bool(result.family_disjoint.get("ok")),
        "family_disjoint": result.family_disjoint,
        "reserved_family_count": int(
            result.family_disjoint.get("reserved_family_count")
            or excl_safe.get("total_reserved")
            or 0
        ),
        "exclusion": excl_safe,
        "namespaces": {
            "family_prefix": HARD_V2_FAMILY_PREFIX,
            "task_id_prefix": HARD_V2_TASK_ID_PREFIX,
            "hard_v1_family_prefix": HARD_V1_FAMILY_PREFIX,
            "hard_v1_task_id_prefix": HARD_V1_TASK_ID_PREFIX,
            "hard_val_family_prefix": HARD_VAL_FAMILY_PREFIX,
            "hard_val_task_id_prefix": HARD_VAL_TASK_ID_PREFIX,
        },
        "final_holdout_generated": False,
    }
    disjoint_path.write_text(json.dumps(proof, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    structural_path = output_dir / "structural_fill_report.json"
    structural_budget = (
        result.provider_budget.to_jsonable(
            structural_attempts=result.structural_attempted,
            structural_accepted=result.structural_accepted,
            structural_rejected=result.structural_rejected,
        )
        if result.provider_budget is not None
        else {
            "structural_offline": {
                "attempted": result.structural_attempted,
                "accepted": result.structural_accepted,
                "rejected": result.structural_rejected,
                "paid_provider_calls": 0,
            }
        }
    )
    structural_path.write_text(
        json.dumps(
            {
                "structural_attempted": result.structural_attempted,
                "structural_accepted": result.structural_accepted,
                "structural_rejected": result.structural_rejected,
                "target_count": result.plan.target_count,
                "generation_mode": result.plan.generation_mode,
                "provider_call_budget": structural_budget,
                "reserved_family_count": (
                    (result.exclusion_meta or {}).get("total_reserved")
                    or result.family_disjoint.get("reserved_family_count")
                ),
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    budget_path = output_dir / "provider_call_budget.json"
    budget_payload = (
        result.provider_budget.to_jsonable(
            structural_attempts=result.structural_attempted or None,
            structural_accepted=result.structural_accepted or None,
            structural_rejected=result.structural_rejected if result.structural_attempted else None,
        )
        if result.provider_budget is not None
        else ProviderCallBudget().to_jsonable(
            structural_attempts=result.structural_attempted or None,
            structural_accepted=result.structural_accepted or None,
            structural_rejected=result.structural_rejected if result.structural_attempted else None,
        )
    )
    budget_path.write_text(
        json.dumps(budget_payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    paths["cell_count_table"] = cell_table_path
    paths["generation_plan"] = plan_path
    paths["family_disjoint_proof"] = disjoint_path
    paths["structural_fill_report"] = structural_path
    paths["provider_call_budget"] = budget_path
    return paths


def assert_hard_train_v2_invariants(
    tasks: Sequence[CanonicalTask],
    *,
    reserved_families: set[str],
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Schema / golden / policy / version / uniqueness / family-disjoint checks."""

    if not tasks:
        raise AssertionError("hard-train-v2 task set is empty")
    if expected_count is not None and len(tasks) != expected_count:
        raise AssertionError(f"expected {expected_count} tasks, got {len(tasks)}")

    task_ids = [t.task_id for t in tasks]
    family_ids = [str(t.metadata.family_id) for t in tasks]
    if len(set(task_ids)) != len(task_ids):
        raise AssertionError("duplicate task_id in hard-train-v2")
    if len(set(family_ids)) != len(family_ids):
        raise AssertionError("duplicate family_id in hard-train-v2")
    for t in tasks:
        if not t.task_id.startswith(HARD_V2_TASK_ID_PREFIX):
            raise AssertionError(f"bad task_id namespace: {t.task_id}")
        if not str(t.metadata.family_id).startswith(HARD_V2_FAMILY_PREFIX):
            raise AssertionError(f"bad family_id namespace: {t.metadata.family_id}")
        if t.split != HARD_V2_SPLIT:
            raise AssertionError(f"{t.task_id} split must be train")
        if t.difficulty != "hard":
            raise AssertionError(f"{t.task_id} difficulty must be hard")
        if t.metadata.synthesis_stage != SYNTHESIS_STAGE:
            raise AssertionError(f"{t.task_id} synthesis_stage mismatch")
        prefix = extract_concept_template_prefix(t)
        if not prefix.startswith("hard_v2_"):
            raise AssertionError(f"{t.task_id} missing hard_v2 concept_template_prefix")
        for term in TERMINAL_ACTIONS:
            if term in prefix:
                raise AssertionError(
                    f"{t.task_id} concept_template_prefix embeds terminal {term}: {prefix}"
                )
        if t.metadata.expected_terminal_action not in TERMINAL_ACTIONS:
            raise AssertionError(f"{t.task_id} bad terminal action")
        if t.task_type not in TASK_TYPES:
            raise AssertionError(f"{t.task_id} bad task_type")

    cells = {(t.task_type, t.metadata.expected_terminal_action) for t in tasks}
    expected_cells = {(tt, act) for tt in TASK_TYPES for act in TERMINAL_ACTIONS}
    missing = sorted(expected_cells - cells)
    if missing:
        raise AssertionError(f"missing target cells: {missing}")

    revalidate_all(tasks)
    family_disjoint = assert_family_disjoint(tasks, reserved_families)
    for fam in family_ids:
        if fam.startswith(HARD_V1_FAMILY_PREFIX) or fam.startswith(HARD_VAL_FAMILY_PREFIX):
            raise AssertionError(f"family namespace collision: {fam}")

    return {
        "ok": True,
        "task_count": len(tasks),
        "unique_task_ids": len(set(task_ids)),
        "unique_family_ids": len(set(family_ids)),
        "cells_present": len(cells),
        "family_disjoint": family_disjoint,
        "concept_template_prefix_count": len({extract_concept_template_prefix(t) for t in tasks}),
        "final_holdout_generated": False,
    }


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


__all__ = [
    "CELL_RECIPES",
    "CELL_WEIGHT_MIDS",
    "HARD_V2_DEFAULT_SEED",
    "HARD_V2_DEFAULT_TARGET_COUNT",
    "HARD_V2_FAMILY_PREFIX",
    "HARD_V2_FLASH_CEILING",
    "HARD_V2_FLASH_TARGET_HIGH",
    "HARD_V2_FLASH_TARGET_LOW",
    "HARD_V2_MIN_PER_CELL",
    "HARD_V2_PRO_CEILING",
    "HARD_V2_PRO_RETRY_MAX",
    "HARD_V2_PRO_RETRY_RATIO",
    "HARD_V2_SOURCE_ARTIFACT",
    "HARD_V2_SOURCE_VERSION",
    "HARD_V2_STRUCTURAL_OVERGEN",
    "HARD_V2_TASK_ID_PREFIX",
    "HARD_V2_TOTAL_PROVIDER_CALL_UPPER",
    "HARD_V2_TOTAL_PROVIDER_CEILING",
    "CellGenerationResult",
    "GenerationPlan",
    "ProviderCallBudget",
    "ProviderCallBudgetExceeded",
    "allocate_cell_quotas",
    "assert_hard_train_v2_invariants",
    "build_generation_plan",
    "expand_cell_specs",
    "extract_concept_template_prefix",
    "generate_hard_train_v2",
    "generate_structural_pool",
    "load_exclusion_families",
    "materialize_openings",
    "prefix_counts_from_tasks",
    "sha256_file",
    "write_hard_train_v2_artifacts",
]
