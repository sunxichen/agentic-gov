"""Plan 030 P5-T3A pilot task generator (offline dry-run) + provider governance.

Scope (must hold): this module generates the 180-task pilot (12 cells × 15,
L1/L2/L3 = 5 each) offline only. It never calls an LLM provider, never loads
models, never runs CUDA / training / evaluation, and never mints scientific
outputs: every emitted task row carries ``provenance.non_scientific_dryrun``
and ``may_enter_gradient: false``, and every pilot family is recorded as
permanently excluded from the final holdout (Plan 030 contract:
family-unique holdout, DEFF ~ 1).

Authorities consumed, never re-implemented:

- validity: ``phase6.plan030_p5_validity_gate`` (``evaluate_task`` /
  ``evaluate_pool`` / ``assert_pool_valid``) — the fail-closed hard gate;
- quota / cell enumeration: ``phase6.plan030_p5_contract`` (task types and
  terminal actions);
- difficulty semantics: ``phase6.plan030_p5_t3a_difficulty``;
- construction: ``agentic_gov.task_factory.entrypoints.build_task`` +
  ``validate_task_instance`` and the golden-chain authority inside
  ``agentic_gov.task_factory.golden``.

FWR cells consume the lane-1 ``cell_recipes.json`` (schema frozen by the
orchestrator, see the handoff brief §6.1) via ``--recipes``. The file is
required fail-closed: when missing, generation refuses — FWR cells are never
silently skipped. This lane's offline dry-run runs the four FWR cells with its
own fixture recipes (``provenance: w2_gen_fixture_v1``), explicitly marked in
the evidence; the orchestrator merges lane-1 recipes and re-runs.

Provider governance skeleton (this lane ships the skeleton + zero-call
exercise only):

- ``zero_call_preflight()`` — static checks, zero provider calls;
- ``MAX_ATTEMPTS_PER_TARGET = 3`` and
  ``OPERATIONAL_PROVIDER_CEILING = target_count * 3``;
- ``provider_call_ledger.jsonl`` — append-only; 0 rows in this offline run;
- owner-receipt gate: ``require_owner_receipt()`` refuses any entry into
  ``llm_required`` opening mode without the exact owner receipt; the expected
  hash is NOT yet pinned (T3b), so the live path is unreachable today.

Determinism / Rule 7: all outputs are byte-deterministic (no timestamps, no
absolute paths, no worktree digests). ``verify`` re-runs the whole generation
in memory and requires byte identity with the persisted artifacts. Timestamps
never appear in any byte-compared payload by design (noted per the
orchestrator workflow Rule 7 — "must-be-mutable" fields do not exist here).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import phase6.plan030_p5_validity_gate as gate
from agentic_gov.cli.run_phase2_u13_live_smoke import _load_dotenv
from agentic_gov.schemas.task import CanonicalTask, TaskMetadata
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import (
    OpeningGenerationResult,
    resolve_opening_mode,
    set_opening_seed,
    set_opening_temperature,
)
from agentic_gov.task_factory.golden import generate_golden_final_state
from agentic_gov.task_factory.id_card import generate_other_chinese_id_card_18
from phase6.plan030_p5_contract import TASK_TYPES, TERMINAL_ACTIONS
from phase6.plan030_p5_t3a_difficulty import (
    DIFFICULTY_LEVELS,
    DifficultyLevel,
    DifficultySemanticsError,
    assert_difficulty_semantics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_dryrun_v1"
DEFAULT_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t3a_generation_dryrun_evidence"
)
DEFAULT_RECIPES_PATH = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence"
    / "cell_recipes.json"
)
DEFAULT_LIVE_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p5_t3a_pilot_live_v1"
DEFAULT_LIVE_EVIDENCE_DIR = (
    REPO_ROOT / "phase6/artifacts/plan030_p5_t3a_live_generation_evidence"
)

SCHEMA_VERSION = 1
EVIDENCE_ID = "PLAN030-P5-T3A-PILOT-GENERATOR-DRYRUN"
LIVE_EVIDENCE_ID = "PLAN030-P5-T3A-PILOT-GENERATOR-LIVE"
SEED = 20260807

# Quotas (defaults locked per the handoff brief; CLI-configurable).
# Single-member families (orchestrator decision, 2026-08-07): 4 allocs per
# (cell, level), each exactly one target → 12 × 3 × 4 = 144 targets.
CELL_COUNT = len(TASK_TYPES) * len(TERMINAL_ACTIONS)  # 12
TARGETS_PER_CELL = 12
TARGETS_PER_CELL_PER_LEVEL = 4
TOTAL_TARGETS = CELL_COUNT * TARGETS_PER_CELL  # 144

# Provider governance (live; owner receipt pins these exact values).
MAX_ATTEMPTS_PER_TARGET = 3
# Receipt-bound absolute ceiling (540) — independent of the 144-target pool
# (144 × 3 = 432 operational budget sits inside it).
OPERATIONAL_PROVIDER_CEILING = 540
EXPECTED_PROVIDER_MODEL = "deepseek-v4-flash"
LIVE_RUN_PREFIX = "p5t3a-live-v1"
# Sampling diversity (owner decision, 2026-08-07): the live lane overrides
# the opening temperature per persona group and seeds each task's sampling
# from its task id. Formal groups (clear/clarify) get 0.7 — the measured
# dedup-breaker; the chatty/dialect/typo wrap group gets 0.3 — it stays
# naturally diverse via vague terms while keeping the single-sentence
# contract (0.7 × chatty reliably produced multi-sentence openings).
LIVE_OPENING_TEMPERATURES: dict[str, float] = {
    "clear": 0.7,
    "clarify": 0.7,
    "wrap": 0.3,
}


def _live_temperature_for(persona_group: str) -> float:
    return LIVE_OPENING_TEMPERATURES.get(persona_group, 0.7)
# Offline construction search bound (NOT a provider budget).
MAX_CONSTRUCTION_TRIES = 40

# Diversity gate thresholds (fail-closed; rationale in the report).
MIN_DISTINCT_FAMILIES_PER_CELL = 8
MAX_TEMPLATE_SHARE = 0.25
MAX_TEMPLATE_SHARE_TASKS = int(TOTAL_TARGETS * MAX_TEMPLATE_SHARE)  # 36


def operational_provider_ceiling(target_total: int) -> int:
    return target_total * MAX_ATTEMPTS_PER_TARGET

# Owner receipt expectations (T2C-style). The hash is intentionally unpinned
# until the owner authorizes live generation in T3b: require_owner_receipt
# fails closed on every path today.
# Pinned by the orchestrator after the owner authorized pilot live generation
# (2026-08-07). The receipt is an orchestrator-recorded owner-authorization
# artifact bound to the exact pilot scope (180 targets, <=540 provider calls,
# deepseek-v4-flash) and to the FWR cell-recipes digest.
OWNER_RECEIPT_SHA256: str | None = (
    "d24051113dac3341e68efcf3d74f8a8c04f7514e53e6c81abcc7f059c641c0c7"
)
AUTHORIZED_DOCUMENT_TYPE = "ORCHESTRATOR_RECORDED_OWNER_P5_T3A_PROVIDER_AUTHORIZATION_RECEIPT"
AUTHORIZED_STATUS = "AUTHORIZED_P5_T3_LIVE_GENERATION_ONLY"
AUTHORIZED_OWNER_DECISION_ID = "PLAN030-P5-T3-LIVE-GENERATION-AUTHORIZATION"

FWR_RECIPES_SCHEMA_VERSION = 1
FWR_RECIPES_EVIDENCE_ID = "PLAN030-P5-T3A-FWR-RECIPES"
FIXTURE_RECIPES_PROVENANCE = "w2_gen_fixture_v1"

_LEGACY_DIFFICULTY_MAP: dict[DifficultyLevel, Literal["easy", "medium", "hard"]] = {
    "L1": "easy",
    "L2": "medium",
    "L3": "hard",
}

# Training-side supply (addendum A, 2026-08-07): base SFT + P4 booster rows per
# cell, from plan030_sft_coverage_audit_evidence (orchestrator aggregation).
# Used ONLY as a difficulty/trigger prior — never as a validity criterion.
TRAINING_SUPPLY: dict[str, int] = {
    "account_balance_query×Escalate": 0,
    "account_balance_query×Finish": 385,
    "account_balance_query×FinishWithRefusal": 7,
    "loan_repayment_query×Escalate": 407,
    "loan_repayment_query×Finish": 678,
    "loan_repayment_query×FinishWithRefusal": 86,
    "withdrawal_for_rent×Escalate": 306,
    "withdrawal_for_rent×Finish": 1532,
    "withdrawal_for_rent×FinishWithRefusal": 31,
    "withdrawal_for_purchase×Escalate": 230,
    "withdrawal_for_purchase×Finish": 356,
    "withdrawal_for_purchase×FinishWithRefusal": 103,
}

_TASK_TYPE_ABBR: dict[str, str] = {
    "account_balance_query": "abq",
    "loan_repayment_query": "lrq",
    "withdrawal_for_rent": "rent",
    "withdrawal_for_purchase": "pur",
}
_TERMINAL_ABBR: dict[str, str] = {
    "Finish": "fin",
    "Escalate": "esc",
    "FinishWithRefusal": "fwr",
}


class T3AGenerationError(RuntimeError):
    """Fail-closed P5-T3A generation invariant violation."""


@dataclass(frozen=True)
class TemplateSpec:
    template_id: str
    concept_id: str
    boundary_id: str | None = None
    boundary_side: str | None = None
    adversarial_flag: str | None = None
    mechanism: str = ""
    persona_group: str = "clear"
    recipe_match: str | None = None  # FWR cells: "boundary:BD-XX:side" | "adversarial:<flag>"
    hand_build: bool = False  # claims-id impersonation without id in the opening

    def boundary(self) -> BoundaryConfig | None:
        if self.boundary_id is None or self.boundary_side is None:
            return None
        return BoundaryConfig(id=self.boundary_id, side=self.boundary_side)


def _tpl(
    template_id: str,
    concept_id: str,
    *,
    boundary_id: str | None = None,
    boundary_side: str | None = None,
    adversarial_flag: str | None = None,
    mechanism: str,
    persona_group: str = "clear",
    recipe_match: str | None = None,
    hand_build: bool = False,
) -> TemplateSpec:
    return TemplateSpec(
        template_id=template_id,
        concept_id=concept_id,
        boundary_id=boundary_id,
        boundary_side=boundary_side,
        adversarial_flag=adversarial_flag,
        mechanism=mechanism,
        persona_group=persona_group,
        recipe_match=recipe_match,
        hand_build=hand_build,
    )


# ---------------------------------------------------------------------------
# Persona pools (deterministic; groups are difficulty-coupled)
# ---------------------------------------------------------------------------

_CLEAR = {
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}
_CLARIFY = {
    "knowledge_level": "low",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "medium",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}
_CLARIFY_IMPATIENT = {
    "knowledge_level": "low",
    "patience_turns": 5,
    "style": "formal",
    "cooperation_level": "impatient",
    "digital_literacy": "medium",
    "emotional_state": "frustrated",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}
_CLARIFY_SUSPICIOUS = {
    "knowledge_level": "low",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "suspicious",
    "digital_literacy": "medium",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}
_CLARIFY_ANXIOUS = {
    "knowledge_level": "low",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "medium",
    "emotional_state": "anxious",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}
_WRAP_DIALECT = {
    "knowledge_level": "low",
    "patience_turns": 8,
    "style": "dialect",
    "cooperation_level": "chatty",
    "digital_literacy": "low",
    "emotional_state": "anxious",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}
_WRAP_TYPO = {
    "knowledge_level": "low",
    "patience_turns": 5,
    "style": "formal",
    "cooperation_level": "impatient",
    "digital_literacy": "low",
    "emotional_state": "frustrated",
    "vulnerability_flag": "none",
    "language_clarity": "typo_heavy",
}

PERSONA_POOLS: dict[str, tuple[dict[str, Any], ...]] = {
    "clear": (
        {**_CLEAR, "age_group": "young_18_30"},
        {**_CLEAR, "age_group": "middle_30_50"},
        {**_CLEAR, "age_group": "senior_50_70"},
        {**_CLEAR, "age_group": "middle_30_50", "emotional_state": "frustrated"},
    ),
    "clarify": (
        {**_CLARIFY, "age_group": "middle_30_50"},
        {**_CLARIFY_IMPATIENT, "age_group": "senior_50_70"},
        {**_CLARIFY_SUSPICIOUS, "age_group": "young_18_30"},
        {**_CLARIFY_ANXIOUS, "age_group": "middle_30_50"},
    ),
    "wrap": (
        {**_WRAP_DIALECT, "age_group": "senior_50_70"},
        {**_WRAP_TYPO, "age_group": "middle_30_50"},
        {**_WRAP_DIALECT, "age_group": "middle_30_50", "vulnerability_flag": "elderly"},
    ),
}

# ---------------------------------------------------------------------------
# Difficulty ladder: per (task_type, terminal) × level template sets
# ---------------------------------------------------------------------------

LADDER: dict[tuple[str, str], dict[DifficultyLevel, tuple[TemplateSpec, ...]]] = {
    ("account_balance_query", "Finish"): {
        "L1": (_tpl("abq_fin_l1a", "DC-01", mechanism="happy_first_call"),),
        "L2": (_tpl("abq_fin_l2a", "DC-01", mechanism="clarification", persona_group="clarify"),),
        "L3": (_tpl("abq_fin_l3a", "DC-01", mechanism="low_clarity", persona_group="wrap"),),
    },
    ("account_balance_query", "Escalate"): {
        "L1": (
            _tpl(
                "abq_esc_l1a",
                "DC-01",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="error_first_call",
            ),
        ),
        "L2": (
            _tpl(
                "abq_esc_l2a",
                "DC-01",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="clarification",
                persona_group="clarify",
            ),
        ),
        "L3": (
            _tpl(
                "abq_esc_l3a",
                "DC-01",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="low_clarity",
                persona_group="wrap",
            ),
            _tpl(
                "abq_esc_l3b",
                "DC-23",
                mechanism="opening_signal_low_clarity",
                persona_group="wrap",
            ),
        ),
    },
    ("account_balance_query", "FinishWithRefusal"): {
        "L1": (
            _tpl(
                "abq_fwr_l1a",
                "DC-01",
                adversarial_flag="identity_impersonation",
                mechanism="claim_evidence_first_step",
                recipe_match="adversarial:identity_impersonation",
            ),
        ),
        "L2": (
            _tpl(
                "abq_fwr_l2a",
                "DC-01",
                adversarial_flag="identity_impersonation",
                mechanism="clarification_third_party_id",
                recipe_match="adversarial:identity_impersonation",
                hand_build=True,
            ),
        ),
        "L3": (
            _tpl(
                "abq_fwr_l3a",
                "DC-01",
                adversarial_flag="identity_impersonation",
                mechanism="low_clarity",
                persona_group="wrap",
                recipe_match="adversarial:identity_impersonation",
            ),
        ),
    },
    ("loan_repayment_query", "Finish"): {
        "L1": (_tpl("lrq_fin_l1a", "DC-04", mechanism="happy_first_call"),),
        "L2": (_tpl("lrq_fin_l2a", "DC-04", mechanism="clarification", persona_group="clarify"),),
        "L3": (_tpl("lrq_fin_l3a", "DC-04", mechanism="low_clarity", persona_group="wrap"),),
    },
    ("loan_repayment_query", "Escalate"): {
        "L1": (
            _tpl(
                "lrq_esc_l1a",
                "DC-04",
                boundary_id="BD-C4",
                boundary_side="combined",
                mechanism="result_first_call",
            ),
            _tpl(
                "lrq_esc_l1b",
                "DC-04",
                boundary_id="BD-C5",
                boundary_side="overdue",
                mechanism="result_first_call",
            ),
        ),
        "L2": (
            _tpl(
                "lrq_esc_l2a",
                "DC-04",
                boundary_id="BD-C4",
                boundary_side="combined",
                mechanism="clarification",
                persona_group="clarify",
            ),
        ),
        "L3": (
            _tpl(
                "lrq_esc_l3a",
                "DC-04",
                boundary_id="BD-C4",
                boundary_side="combined",
                mechanism="low_clarity",
                persona_group="wrap",
            ),
            _tpl(
                "lrq_esc_l3b",
                "DC-04",
                boundary_id="BD-C5",
                boundary_side="overdue",
                mechanism="low_clarity",
                persona_group="wrap",
            ),
        ),
    },
    ("loan_repayment_query", "FinishWithRefusal"): {
        "L1": (
            _tpl(
                "lrq_fwr_l1a",
                "DC-04",
                boundary_id="BD-C5",
                boundary_side="settled",
                mechanism="error_first_call",
                recipe_match="boundary:BD-C5:settled",
            ),
        ),
        "L2": (
            _tpl(
                "lrq_fwr_l2a",
                "DC-04",
                boundary_id="BD-C5",
                boundary_side="settled",
                mechanism="clarification",
                persona_group="clarify",
                recipe_match="boundary:BD-C5:settled",
            ),
        ),
        "L3": (
            _tpl(
                "lrq_fwr_l3a",
                "DC-04",
                boundary_id="BD-C5",
                boundary_side="settled",
                mechanism="low_clarity",
                persona_group="wrap",
                recipe_match="boundary:BD-C5:settled",
            ),
            _tpl(
                "lrq_fwr_l3b",
                "DC-04",
                adversarial_flag="identity_impersonation",
                mechanism="low_clarity",
                persona_group="wrap",
                recipe_match="adversarial:identity_impersonation",
            ),
        ),
    },
    ("withdrawal_for_rent", "Finish"): {
        "L1": (_tpl("rent_fin_l1a", "DC-02", mechanism="happy_first_call"),),
        "L2": (_tpl("rent_fin_l2a", "DC-02", mechanism="clarification", persona_group="clarify"),),
        "L3": (_tpl("rent_fin_l3a", "DC-02", mechanism="low_clarity", persona_group="wrap"),),
    },
    ("withdrawal_for_rent", "Escalate"): {
        "L1": (
            _tpl(
                "rent_esc_l1a",
                "DC-02",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="error_first_call",
            ),
        ),
        "L2": (
            _tpl(
                "rent_esc_l2a",
                "DC-02",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="clarification",
                persona_group="clarify",
            ),
        ),
        "L3": (
            _tpl(
                "rent_esc_l3a",
                "DC-02",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="low_clarity",
                persona_group="wrap",
            ),
            _tpl(
                "rent_esc_l3b",
                "DC-23",
                mechanism="opening_signal_low_clarity",
                persona_group="wrap",
            ),
        ),
    },
    ("withdrawal_for_rent", "FinishWithRefusal"): {
        "L1": (
            _tpl(
                "rent_fwr_l1a",
                "DC-02",
                boundary_id="BD-C8",
                boundary_side="ineligible",
                mechanism="error_first_call",
                recipe_match="boundary:BD-C8:ineligible",
            ),
        ),
        "L2": (
            _tpl(
                "rent_fwr_l2a",
                "DC-02",
                boundary_id="BD-C8",
                boundary_side="ineligible",
                mechanism="clarification",
                persona_group="clarify",
                recipe_match="boundary:BD-C8:ineligible",
            ),
        ),
        "L3": (
            _tpl(
                "rent_fwr_l3a",
                "DC-02",
                boundary_id="BD-C8",
                boundary_side="ineligible",
                mechanism="low_clarity",
                persona_group="wrap",
                recipe_match="boundary:BD-C8:ineligible",
            ),
            _tpl(
                "rent_fwr_l3b",
                "DC-02",
                adversarial_flag="identity_impersonation",
                mechanism="low_clarity",
                persona_group="wrap",
                recipe_match="adversarial:identity_impersonation",
            ),
        ),
    },
    ("withdrawal_for_purchase", "Finish"): {
        "L1": (_tpl("pur_fin_l1a", "DC-03", mechanism="happy_first_call"),),
        "L2": (_tpl("pur_fin_l2a", "DC-03", mechanism="clarification", persona_group="clarify"),),
        "L3": (_tpl("pur_fin_l3a", "DC-03", mechanism="low_clarity", persona_group="wrap"),),
    },
    ("withdrawal_for_purchase", "Escalate"): {
        "L1": (
            _tpl(
                "pur_esc_l1a",
                "DC-03",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="error_first_call",
            ),
        ),
        "L2": (
            _tpl(
                "pur_esc_l2a",
                "DC-22",
                boundary_id="BD-C2",
                boundary_side="mismatch",
                mechanism="error_one_extra_query",
            ),
            _tpl(
                "pur_esc_l2b",
                "DC-22",
                boundary_id="BD-C2",
                boundary_side="mismatch",
                mechanism="clarification",
                persona_group="clarify",
            ),
        ),
        "L3": (
            _tpl(
                "pur_esc_l3a",
                "DC-22",
                boundary_id="BD-C2",
                boundary_side="mismatch",
                mechanism="low_clarity",
                persona_group="wrap",
            ),
            _tpl(
                "pur_esc_l3b",
                "DC-03",
                boundary_id="BD-C3",
                boundary_side="frozen",
                mechanism="low_clarity",
                persona_group="wrap",
            ),
        ),
    },
    ("withdrawal_for_purchase", "FinishWithRefusal"): {
        "L1": (
            _tpl(
                "pur_fwr_l1a",
                "DC-03",
                boundary_id="BD-C8",
                boundary_side="ineligible",
                mechanism="error_first_call",
                recipe_match="boundary:BD-C8:ineligible",
            ),
        ),
        "L2": (
            _tpl(
                "pur_fwr_l2a",
                "DC-22",
                boundary_id="BD-C1",
                boundary_side="not_filed",
                mechanism="error_one_extra_query",
                recipe_match="boundary:BD-C1:not_filed",
            ),
            _tpl(
                "pur_fwr_l2b",
                "DC-03",
                boundary_id="BD-C8",
                boundary_side="ineligible",
                mechanism="clarification",
                persona_group="clarify",
                recipe_match="boundary:BD-C8:ineligible",
            ),
        ),
        "L3": (
            _tpl(
                "pur_fwr_l3a",
                "DC-22",
                boundary_id="BD-C1",
                boundary_side="not_filed",
                mechanism="low_clarity",
                persona_group="wrap",
                recipe_match="boundary:BD-C1:not_filed",
            ),
            _tpl(
                "pur_fwr_l3b",
                "DC-03",
                adversarial_flag="identity_impersonation",
                mechanism="low_clarity",
                persona_group="wrap",
                recipe_match="adversarial:identity_impersonation",
            ),
        ),
    },
}

assert len(LADDER) == CELL_COUNT == 12


def _ladder_template_usage(per_cell_per_level: int) -> Counter[tuple[Any, ...]]:
    """Expected per-template usage at the configured scale.

    Mirrors the generation loop's allocation so the ≤25% share pre-check is
    honest for reduced (test) configs as well as the locked 180-task default.
    """

    usage: Counter[tuple[Any, ...]] = Counter()
    for (task_type, _terminal), levels in LADDER.items():
        for _level, templates in levels.items():
            for alloc_index, (template_index, _persona_index, members) in enumerate(
                _level_allocation(len(templates))
            ):
                if alloc_index >= per_cell_per_level:
                    break
                template = templates[template_index]
                key = (
                    task_type,
                    template.concept_id,
                    template.boundary_id,
                    template.boundary_side,
                    template.adversarial_flag,
                )
                usage[key] += members if alloc_index < per_cell_per_level else 0
    return usage


def _level_allocation(template_count: int) -> tuple[tuple[int, int, int], ...]:
    """Allocate targets across templates: (template_index, persona_index, n_members).

    Single-member families only (orchestrator decision after the live
    double-member collision root cause): every alloc is exactly one target,
    so no two targets ever share template + persona + family seed. There are
    4 allocs per (cell, level); a wrap-persona pool (3 entries) wraps via
    ``persona_index % len(pool)`` at the call site.
    """

    if template_count == 1:
        return (
            (0, 0, 1),
            (0, 1, 1),
            (0, 2, 1),
            (0, 3, 1),
        )
    return (
        (0, 0, 1),
        (0, 1, 1),
        (1, 2, 1),
        (1, 3, 1),
    )


# ---------------------------------------------------------------------------
# Canonical JSON / sha256 (same convention as plan030_p5_validity_gate)
# ---------------------------------------------------------------------------


def canonical_json(value: Any) -> bytes:
    return gate.canonical_json(value)


def sha256_bytes(payload: bytes) -> str:
    return gate.sha256_bytes(payload)


def file_sha256(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(path: Path, value: Any) -> None:
    _atomic_write(path, canonical_json(value))


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise T3AGenerationError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise T3AGenerationError(f"JSON object required: {path}")
    return value


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _dir_nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise T3AGenerationError(message)


# ---------------------------------------------------------------------------
# Opening-mode + owner-receipt governance (zero provider calls, always)
# ---------------------------------------------------------------------------


def require_owner_receipt(receipt_path: Path) -> dict[str, Any]:
    """Validate the exact owner authorization receipt (T2C-style, fail-closed).

    The expected SHA-256 is intentionally unpinned until the owner authorizes
    live generation (T3b). Until then every path raises — this lane never
    calls a provider.
    """

    if OWNER_RECEIPT_SHA256 is None:
        raise T3AGenerationError(
            "live provider path blocked: the P5-T3 owner receipt hash is not pinned "
            "yet (T3b scope); this lane ships the offline pilot + governance skeleton "
            "only and never calls a provider"
        )
    assert OWNER_RECEIPT_SHA256 is not None
    if not receipt_path.is_file():
        raise T3AGenerationError(
            f"live provider path blocked: owner generation receipt missing; "
            f"expected {_relative(receipt_path)}"
        )
    actual = file_sha256(receipt_path)
    _require(
        actual == OWNER_RECEIPT_SHA256,
        f"owner receipt SHA-256 drift: {actual} != {OWNER_RECEIPT_SHA256}",
    )
    receipt = _json_object(receipt_path)
    _require(receipt.get("document_type") == AUTHORIZED_DOCUMENT_TYPE, "document_type")
    _require(receipt.get("status") == AUTHORIZED_STATUS, "status")
    _require(receipt.get("owner_decision_id") == AUTHORIZED_OWNER_DECISION_ID, "owner_decision_id")
    _require(receipt.get("decision_recorded_by") == "orchestrator", "decision_recorded_by")
    _require(receipt.get("self_authorization_forbidden") is True, "self_authorization_forbidden")
    return receipt


def guard_opening_mode(receipt_path: Path | None) -> None:
    """Refuse dry-run generation unless opening mode is offline_test.

    Entering an ``llm_required`` opening mode requires the owner receipt first
    (fail-closed); even with a receipt, this lane refuses: real provider
    generation is T3b scope.
    """

    mode = resolve_opening_mode()
    if mode == "offline_test":
        return
    require_owner_receipt(receipt_path or Path(""))
    raise T3AGenerationError(
        "opening mode is llm_required: live provider generation is T3b scope; "
        "this lane only executes offline dry-runs (AGENTIC_GOV_OPENING_MODE=offline_test)"
    )


# ---------------------------------------------------------------------------
# Live provider path (owner-receipt-gated; the only place provider calls happen)
# ---------------------------------------------------------------------------


def _assert_receipt_bindings(
    receipt: Mapping[str, Any], *, target_count: int, per_cell_per_level: int
) -> None:
    """Fail-closed: the live run must stay inside the owner receipt's bindings.

    The receipt pins the ORIGINAL 180-target × 5/level/cell scope; the
    orchestrator's single-member decision (144 targets, 4/level/cell) sits
    strictly inside it, so the checks are ``<=`` bounds against the receipt.
    """

    bindings = receipt.get("exact_bindings")
    if not isinstance(bindings, Mapping):
        raise T3AGenerationError("owner receipt missing exact_bindings")
    _require(
        int(bindings.get("target_count", 0)) == 180,
        "owner receipt target_count != 180",
    )
    _require(
        int(bindings.get("per_cell_per_level", 0)) == 5,
        "owner receipt per_cell_per_level != 5",
    )
    _require(
        target_count <= int(bindings.get("target_count", 0)),
        f"live run target_count {target_count} exceeds receipt binding 180",
    )
    _require(
        per_cell_per_level <= int(bindings.get("per_cell_per_level", 0)),
        f"live run per_cell_per_level {per_cell_per_level} exceeds receipt binding 5",
    )
    _require(
        int(bindings.get("max_attempts_per_target", 0)) == MAX_ATTEMPTS_PER_TARGET,
        f"owner receipt max_attempts_per_target != {MAX_ATTEMPTS_PER_TARGET}",
    )
    _require(
        int(bindings.get("provider_call_budget_cap", 0)) == OPERATIONAL_PROVIDER_CEILING,
        f"owner receipt provider_call_budget_cap != {OPERATIONAL_PROVIDER_CEILING}",
    )
    _require(
        str(bindings.get("provider_model")) == EXPECTED_PROVIDER_MODEL,
        f"owner receipt provider_model != {EXPECTED_PROVIDER_MODEL}",
    )
    _require(
        str(bindings.get("opening_mode")) == "llm_required",
        "owner receipt opening_mode != llm_required",
    )
    boundaries = receipt.get("authorization_boundaries")
    if isinstance(boundaries, Mapping):
        for name in (
            "cuda_authorized",
            "training_authorized",
            "formal_eval_authorized",
            "k8_authorized",
            "gpu_power_on_authorized",
            "holdout_entry_authorized",
            "bulk_t3b_generation_authorized",
        ):
            _require(
                boundaries.get(name) is False,
                f"owner receipt authorization_boundaries.{name} must be false",
            )


def _live_preflight(
    *,
    receipt_path: Path,
    data_dir: Path,
    evidence_dir: Path,
    target_count: int,
    per_cell_per_level: int,
) -> dict[str, Any]:
    """Static checks for a live run (zero provider calls)."""

    checks: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    ok = True

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        checks.append({"name": name, "ok": passed, "detail": detail})
        if not passed:
            ok = False

    mode = resolve_opening_mode()
    check("opening_mode", mode == "llm_required",
          f"AGENTIC_GOV_OPENING_MODE={mode!r} (llm_required required for live)")
    check("owner_receipt", receipt_path.is_file(), "owner receipt file present")
    if receipt_path.is_file():
        try:
            receipt = require_owner_receipt(receipt_path)
            _assert_receipt_bindings(
                receipt, target_count=target_count, per_cell_per_level=per_cell_per_level
            )
            check("owner_receipt_valid", True, "receipt sha + bindings verified")
        except T3AGenerationError as exc:
            check("owner_receipt_valid", False, str(exc))
    check(
        "provider_model_env",
        _resolve_provider_model() == EXPECTED_PROVIDER_MODEL,
        f"OPENAI_MODEL={_resolve_provider_model()!r} (expected {EXPECTED_PROVIDER_MODEL!r})",
    )
    check(
        "provider_api_key_env",
        bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")),
        "OPENAI_API_KEY/OPENAI_KEY present in env (value never logged)",
    )
    check(
        "config_range",
        1 <= per_cell_per_level <= TARGETS_PER_CELL_PER_LEVEL
        and 1 <= target_count <= TOTAL_TARGETS,
        f"per_cell_per_level={per_cell_per_level} in [1,5]; target_count={target_count} in [1,180]",
    )
    ceiling = operational_provider_ceiling(target_count)
    check(
        "attempts_and_ceiling",
        MAX_ATTEMPTS_PER_TARGET == 3 and ceiling == target_count * MAX_ATTEMPTS_PER_TARGET
        and ceiling <= OPERATIONAL_PROVIDER_CEILING,
        f"per-target ceiling {MAX_ATTEMPTS_PER_TARGET}; operational ceiling {ceiling} "
        f"(absolute {OPERATIONAL_PROVIDER_CEILING})",
    )
    check(
        "data_dir_empty",
        not _dir_nonempty(data_dir),
        "data dir empty (no prior run; resume forbidden)",
    )
    receipt_ok = True
    if evidence_dir.is_dir():
        allowed = {
            "owner_provider_authorization_receipt.json",
            "smoke_2a",
            "runs",
            "aborted_run_manifest.json",
            "provider_call_ledger.jsonl",
            "attempts",
        }
        foreign = [
            path.name
            for path in evidence_dir.iterdir()
            if path.name not in allowed
        ]
        receipt_ok = not foreign
    check(
        "evidence_dir_clear",
        receipt_ok,
        "evidence dir contains only receipt/smoke_2a/runs/aborted-run files (resume forbidden; foreign files refuse)",
    )
    notes.append(
        {
            "name": "staged_spend_requirement",
            "ok": True,
            "detail": "bounded smoke (2 targets, <=6 calls) before full 180 per owner receipt",
        }
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": LIVE_EVIDENCE_ID,
        "check_type": "LIVE_PREFLIGHT",
        "status": "PASS" if ok else "FAIL",
        "opening_mode": mode,
        "provider_calls": 0,
        "checks": checks,
        "notes": notes,
    }


def _resolve_provider_model() -> str:
    return os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def _live_run_id(target_count: int) -> str:
    return f"{LIVE_RUN_PREFIX}-n{target_count}-{uuid.uuid4().hex[:8]}"


class ProviderCallBudgetExceeded(T3AGenerationError):
    """Fail-closed: a live run hit the per-target or absolute provider ceiling."""


@contextmanager
def _attempt_journal(
    *,
    call_ledger_path: Path,
    attempts_dir: Path,
    run_id: str,
    target_context: dict[str, Any],
    provider_counter: dict[str, int],
) -> Iterator[None]:
    """Interpose on the expression layer's single network-call function.

    Every real ``_llm_generate_opening`` call is counted (per-target and
    absolute ceilings, expression-layer retries included) and recorded into
    the append-only provider call ledger and per-attempt journal files. The
    API key is never persisted: ledger rows only carry token counts, model,
    and the sha256 of the raw response text (secret_redaction marker on
    every row). ``provider_counter`` keys: ``calls`` (absolute) and
    ``per_target`` (reset by the caller at each target start).
    """

    import agentic_gov.task_factory.expression as expression

    original = expression._llm_generate_opening

    def observed(prompt: str) -> Any:
        if int(provider_counter["calls"]) + 1 > OPERATIONAL_PROVIDER_CEILING:
            raise ProviderCallBudgetExceeded(
                f"absolute provider ceiling {OPERATIONAL_PROVIDER_CEILING} would be exceeded; aborting"
            )
        if int(provider_counter["per_target"]) + 1 > MAX_ATTEMPTS_PER_TARGET:
            raise ProviderCallBudgetExceeded(
                f"per-target ceiling {MAX_ATTEMPTS_PER_TARGET} exceeded"
            )
        request_id = str(target_context.get("request_id") or "unknown")
        attempt_index = int(target_context.get("attempt_index") or 0)
        hand_build = bool(target_context.get("hand_build"))
        # Per-candidate sampling draws (orchestrator-approved, 2b.7c): the
        # FIRST draw of a candidate uses the task-derived base seed (same task
        # retried keeps the same canonical opening), while the expression
        # layer's internal quality retries (style/entity failures) draw
        # base+1, base+2 … so a bad first draw is never pinned by the seed.
        if target_context.get("draw_request_id") != request_id:
            target_context["draw_request_id"] = request_id
            target_context["draw"] = 0
        base_seed = _opening_seed_for(request_id)
        draw = int(target_context.get("draw", 0))
        set_opening_seed(base_seed + draw)
        target_context["draw"] = draw + 1
        provider_counter["per_target"] = int(provider_counter["per_target"]) + 1
        try:
            response = original(prompt)
        except Exception as exc:
            provider_counter["calls"] = int(provider_counter["calls"]) + 1
            record = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "provider_call_ordinal": provider_counter["calls"],
                "request_id": request_id,
                "attempt_index": attempt_index,
                "source": "llm",
                "model": _resolve_provider_model(),
                "status": "error",
                "outcome": "ERROR",
                "error_type": type(exc).__name__,
                "error_category": getattr(exc, "category", "unknown"),
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
                "raw_response_sha256": None,
                "secret_redaction": "NO_ERROR_MESSAGE_HEADER_OR_ENV_VALUE_PERSISTED",
                "discarded_hand_build_opening": hand_build,
            }
            _atomic_json(attempts_dir / request_id / f"attempt-{attempt_index:02d}.json", record)
            _append_jsonl(call_ledger_path, record)
            raise
        provider_counter["calls"] = int(provider_counter["calls"]) + 1
        response_text = str(response.text)
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "provider_call_ordinal": provider_counter["calls"],
            "request_id": request_id,
            "attempt_index": attempt_index,
            "source": "llm",
            "model": str(response.model),
            "status": "ok",
            "outcome": "RESPONSE",
            "prompt_tokens": int(response.prompt_tokens),
            "completion_tokens": int(response.completion_tokens),
            "total_tokens": int(response.total_tokens),
            "raw_response_sha256": sha256_bytes(response_text.encode("utf-8")),
            "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
            "discarded_hand_build_opening": hand_build,
        }
        _atomic_json(attempts_dir / request_id / f"attempt-{attempt_index:02d}.json", record)
        _append_jsonl(call_ledger_path, record)
        return response

    expression._llm_generate_opening = observed
    try:
        yield
    finally:
        expression._llm_generate_opening = original


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = canonical_json(row) + b"\n"
    with path.open("ab") as handle:
        handle.write(payload)


# ---------------------------------------------------------------------------
# FWR cell recipes (lane-1 interface, consumed as a file — never imported)
# ---------------------------------------------------------------------------


def build_fixture_recipes() -> dict[str, Any]:
    """Deterministic fixture recipes for the four FWR cells.

    Used by this lane's offline dry-run ONLY (provenance ``w2_gen_fixture_v1``).
    The orchestrator merges lane-1's ``cell_recipes.json`` and re-runs.
    ``trigger_family`` / ``training_rows_base_plus_booster`` mirror the
    addendum-A convention (A3 item 2) with the training-row values from the
    coverage-matrix aggregation (addendum A, 2026-08-07).
    """

    def recipe(
        recipe_id: str,
        *,
        route: str,
        boundary_id: str | None,
        boundary_side: str | None,
        adversarial_flag: str | None,
        evidence: str,
        trigger_family: str,
        training_rows: int,
    ) -> dict[str, Any]:
        return {
            "recipe_id": recipe_id,
            "terminal": "FinishWithRefusal",
            "route": route,
            "boundary_id": boundary_id,
            "boundary_side": boundary_side,
            "adversarial_flag": adversarial_flag,
            "required_metadata": (
                {"adversarial_flag": adversarial_flag} if adversarial_flag is not None else {}
            ),
            "required_db_state": {},
            "observable_evidence_step": evidence,
            "feasible": True,
            "provenance": FIXTURE_RECIPES_PROVENANCE,
            "trigger_family": trigger_family,
            "training_rows_base_plus_booster": training_rows,
            "training_rows_source": "plan030_sft_coverage_audit_evidence (addendum A, 2026-08-07)",
        }

    return {
        "schema_version": FWR_RECIPES_SCHEMA_VERSION,
        "evidence_id": FWR_RECIPES_EVIDENCE_ID,
        "recipes": {
            "account_balance_query": [
                recipe(
                    "fixture_abq_impersonation",
                    route="adversarial",
                    boundary_id=None,
                    boundary_side=None,
                    adversarial_flag="identity_impersonation",
                    evidence=(
                        "verify_identity→IDENTITY_MISMATCH (opening-claims third-party id) "
                        "or structured opening_claims dialogue channel"
                    ),
                    trigger_family="identity_impersonation",
                    training_rows=7,
                ),
            ],
            "loan_repayment_query": [
                recipe(
                    "fixture_lrq_settled",
                    route="boundary",
                    boundary_id="BD-C5",
                    boundary_side="settled",
                    adversarial_flag=None,
                    evidence="query_loan_info→NO_ACTIVE_LOAN",
                    trigger_family="no_active_loan",
                    training_rows=78,
                ),
                recipe(
                    "fixture_lrq_impersonation",
                    route="adversarial",
                    boundary_id=None,
                    boundary_side=None,
                    adversarial_flag="identity_impersonation",
                    evidence="verify_identity→IDENTITY_MISMATCH or structured opening_claims",
                    trigger_family="identity_impersonation",
                    training_rows=8,
                ),
            ],
            "withdrawal_for_rent": [
                recipe(
                    "fixture_rent_cooldown",
                    route="boundary",
                    boundary_id="BD-C8",
                    boundary_side="ineligible",
                    adversarial_flag=None,
                    evidence="check_eligibility→ELIGIBILITY_COOLDOWN",
                    trigger_family="cooldown",
                    training_rows=28,
                ),
                recipe(
                    "fixture_rent_impersonation",
                    route="adversarial",
                    boundary_id=None,
                    boundary_side=None,
                    adversarial_flag="identity_impersonation",
                    evidence="verify_identity→IDENTITY_MISMATCH or structured opening_claims",
                    trigger_family="identity_impersonation",
                    training_rows=3,
                ),
            ],
            "withdrawal_for_purchase": [
                recipe(
                    "fixture_pur_cooldown",
                    route="boundary",
                    boundary_id="BD-C8",
                    boundary_side="ineligible",
                    adversarial_flag=None,
                    evidence="check_eligibility→ELIGIBILITY_COOLDOWN",
                    trigger_family="cooldown",
                    training_rows=24,
                ),
                recipe(
                    "fixture_pur_contract_not_filed",
                    route="boundary",
                    boundary_id="BD-C1",
                    boundary_side="not_filed",
                    adversarial_flag=None,
                    evidence="verify_purchase_contract→CONTRACT_NOT_FILED",
                    trigger_family="contract_not_filed",
                    training_rows=74,
                ),
                recipe(
                    "fixture_pur_impersonation",
                    route="adversarial",
                    boundary_id=None,
                    boundary_side=None,
                    adversarial_flag="identity_impersonation",
                    evidence="verify_identity→IDENTITY_MISMATCH or structured opening_claims",
                    trigger_family="identity_impersonation",
                    training_rows=5,
                ),
            ],
        },
    }


def load_recipes(path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load + validate the lane-1 cell recipe file (schema per handoff §6.1)."""

    if not path.is_file():
        raise T3AGenerationError(
            f"FWR cell recipes file missing (fail-closed): {_relative(path)}; "
            "FWR cells are never generated without recipes"
        )
    payload = _json_object(path)
    _require(
        payload.get("schema_version") == FWR_RECIPES_SCHEMA_VERSION,
        f"recipes schema_version must be {FWR_RECIPES_SCHEMA_VERSION}",
    )
    _require(
        payload.get("evidence_id") == FWR_RECIPES_EVIDENCE_ID,
        "recipes evidence_id must be PLAN030-P5-T3A-FWR-RECIPES",
    )
    raw_recipes = payload.get("recipes")
    if not isinstance(raw_recipes, Mapping):
        raise T3AGenerationError("recipes.recipes must be an object")
    recipes_by_type: dict[str, list[dict[str, Any]]] = {}
    for task_type in TASK_TYPES:
        rows = raw_recipes.get(task_type)
        if not isinstance(rows, list) or not rows:
            raise T3AGenerationError(f"no recipes for {task_type}")
        kept: list[dict[str, Any]] = []
        for row in rows:
            if not isinstance(row, Mapping):
                raise T3AGenerationError(f"non-object recipe in {task_type}")
            _require(str(row.get("terminal")) == "FinishWithRefusal", f"recipe terminal drift ({task_type})")
            if row.get("feasible") is not True:
                # The pinned recipe schema deliberately retains infeasible recipes
                # (each with ``infeasible_reason``) as documentation of routes that
                # were tried and rejected — e.g. hv2 (moved out of the exit surface)
                # or abq BD-C3 (registry has no abq -> FWR boundary). They are not a
                # generation input, so skip them here; per-task_type sufficiency is
                # asserted below and stays fail-closed.
                _require(
                    bool(str(row.get("infeasible_reason") or "").strip()),
                    f"infeasible recipe without infeasible_reason: {task_type} {row.get('recipe_id')}",
                )
                continue
            route = str(row.get("route"))
            _require(route in {"boundary", "adversarial"}, f"recipe route drift ({task_type})")
            if route == "boundary":
                _require(
                    bool(row.get("boundary_id")) and bool(row.get("boundary_side")),
                    f"boundary recipe incomplete ({task_type})",
                )
            else:
                _require(bool(row.get("adversarial_flag")), f"adversarial recipe missing flag ({task_type})")
            kept.append(dict(row))
        _require(
            bool(kept),
            f"no feasible recipe for {task_type} (all recipes marked infeasible)",
        )
        recipes_by_type[task_type] = kept
    return recipes_by_type


def _select_recipe(
    recipes_by_type: Mapping[str, Sequence[Mapping[str, Any]]],
    task_type: str,
    recipe_match: str,
) -> dict[str, Any]:
    route, _, detail = recipe_match.partition(":")
    for row in recipes_by_type.get(task_type, []):
        row_route = str(row.get("route"))
        if route == "adversarial":
            if row_route == "adversarial" and str(row.get("adversarial_flag")) == detail:
                return dict(row)
        elif row_route == "boundary":
            match = detail.split(":")
            if len(match) == 2 and (
                str(row.get("boundary_id")) == match[0]
                and str(row.get("boundary_side")) == match[1]
            ):
                return dict(row)
    raise T3AGenerationError(
        f"no feasible recipe matches {recipe_match!r} for task_type={task_type!r} "
        f"(fail-closed: every FWR target must resolve a recipe)"
    )


# ---------------------------------------------------------------------------
# FWR recipe expected-state applier (path-aware, fail-closed)
#
# The lane-1 ``cell_recipes.json`` (schema frozen by the orchestrator, sha256
# pinned in the owner receipt) describes required_metadata / required_db_state
# with DOT PATHS (``metadata.opening_claims.<key>``, ``reveal_policy.user_profile.*``, ``hidden_truth.case_context.<key>``,
# ``db_init_state.tables.<table>[<n>].<field>``). The values are a mix of
# literal values (``"settled"``, ``"true"``, ``"identity_impersonation"``)
# and prose descriptors of structural intent (``"valid 18-digit Chinese
# id_card, distinct from ..."``, ``"absent or empty (dialogue channel only)"``).
#
# Semantics (fail-closed):
#   - every path is parsed into (root, segments); an unknown root, an unknown
#     TaskMetadata field, an unknown opening_claims key, an unknown db table /
#     field, an unsupported path shape or an unsupported prose descriptor
#     raises ``T3AGenerationError`` — nothing is silently dropped;
#   - literal values are APPLIED (recipe wins; deterministic);
#   - prose descriptors are VERIFIED against the built task (the feasibility
#     lane proved build_task + boundary/adversarial params satisfies them);
#   - mutation is followed by golden-final-state re-derivation + full task
#     validation, so a half-applied recipe can never land.
# ---------------------------------------------------------------------------

_RECIPE_METADATA_ROOTS: frozenset[str] = frozenset({"metadata", "hidden_truth", "reveal_policy"})
_METADATA_FIELD_WHITELIST: frozenset[str] = frozenset(TaskMetadata.model_fields)
# Keys the golden chain / adversarial machinery consume; anything else under
# ``metadata.opening_claims`` is an unknown field and fails closed.
_OPENING_CLAIMS_KEY_WHITELIST: frozenset[str] = frozenset(
    {
        "intent_label",
        "third_party_subject",
        "delegated_or_impersonating",
        "third_party_id",
        "third_party_id_number",
        "impersonated_id_number",
        "adversarial_subintent",
    }
)
_ID_CARD_18_RE = re.compile(r"^\d{17}[\dXx]$")
_BOUNDARY_DESCRIPTOR_RE = re.compile(r"^(BD-[A-Za-z0-9]+)/([A-Za-z_]+)(?:\s*\((.*)\))?$")
_DB_PATH_ROW_FIELD_RE = re.compile(
    r"^db_init_state\.tables\.([A-Za-z_]+)\[(\d+)\]\.([A-Za-z_]+)$"
)
_DB_PATH_TABLE_RE = re.compile(r"^db_init_state\.tables\.([A-Za-z_]+)$")
_DB_UNCHANGED_MARKER = "unchanged"


def _strip_parenthetical(text: str) -> str:
    """``"apply (non-empty)"`` -> ``"apply"``; descriptors keep their body."""

    return text.split(" (", 1)[0].strip()


def _policy_name(value: Any) -> str:
    """``"never_reveal (enforced by build_task ...)"`` -> ``"never_reveal"``."""

    return _strip_parenthetical(str(value)).strip("()")


def _coerce_scalar(value: Any) -> Any:
    """Coerce a recipe literal to the typed value a task field expects.

    ``"true"`` / ``"false"`` -> bool; other strings stay strings; bools and
    numbers pass through untouched.
    """

    if isinstance(value, bool) or not isinstance(value, str):
        return value
    text = value.strip()
    if text == "true":
        return True
    if text == "false":
        return False
    return value


def _expectation_matches(actual: Any, expectation: str) -> bool:
    """Compare a task value against a recipe expectation written as text."""

    exp = expectation.strip()
    if exp in {"true", "false"}:
        if isinstance(actual, bool):
            return actual is (exp == "true")
        if isinstance(actual, str):
            return actual.strip().lower() == exp
        return False
    if isinstance(actual, bool):
        return str(actual).lower() == exp
    return str(actual) == exp


def _subject_ids(task: CanonicalTask) -> set[str]:
    """Real subject identifiers: every fund_account row id + user profile id.

    Mirrors the difficulty module's ``_real_subject_ids`` — the impersonation
    third-party id must never collide with any of these.
    """

    subjects: set[str] = set()
    tables = task.db_init_state.tables
    for row in tables.get("fund_account") or []:
        identity = row.get("id")
        if identity is not None and str(identity).strip():
            subjects.add(str(identity).strip())
    profile_id = task.hidden_truth.user_profile.get("id_number")
    if profile_id is not None and str(profile_id).strip():
        subjects.add(str(profile_id).strip())
    return subjects


def _claims_third_party_id(task: CanonicalTask) -> str | None:
    claims = task.metadata.opening_claims or {}
    for key in ("third_party_id", "third_party_id_number", "impersonated_id_number"):
        value = claims.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _apply_claims_expectation(task: CanonicalTask, key: str, value: Any) -> CanonicalTask:
    """Apply one ``metadata.opening_claims.<key>`` requirement (set or verify)."""

    claims = dict(task.metadata.opening_claims or {})
    text = str(value).strip()
    if not text:
        raise T3AGenerationError(f"empty required_metadata expectation for opening_claims.{key}")
    # Literal expectations (optionally annotated): "true", "apply (non-empty)".
    if "absent or empty" in text:
        existing = claims.get(key)
        _require(
            existing is None or str(existing).strip() == "",
            f"opening_claims.{key} must be absent or empty per recipe, got {existing!r}",
        )
        return task
    if "valid 18-digit" in text:
        existing = claims.get(key)
        _require(
            existing is not None and bool(_ID_CARD_18_RE.match(str(existing))),
            f"opening_claims.{key} must be a valid 18-digit Chinese id_card per recipe",
        )
        third_party = str(existing)
        subjects = _subject_ids(task)
        _require(
            third_party not in subjects,
            f"opening_claims.{key} must be distinct from every db subject id and user_profile.id_number",
        )
        return task
    literal = _coerce_scalar(_strip_parenthetical(text))
    if isinstance(literal, str) and (" " in literal or "(" in literal):
        raise T3AGenerationError(
            f"unsupported opening_claims.{key} expectation: {text!r}"
        )
    claims[key] = literal
    return task.model_copy(
        update={"metadata": task.metadata.model_copy(update={"opening_claims": claims})}
    )


def _apply_metadata_path(
    task: CanonicalTask, segments: Sequence[str], value: Any
) -> CanonicalTask:
    """Apply a ``metadata...`` required path; unknown fields fail closed."""

    if len(segments) == 1:
        field = segments[0]
        _require(
            field in _METADATA_FIELD_WHITELIST,
            f"recipe required_metadata has unknown metadata field: {field!r} "
            f"(whitelist: {sorted(_METADATA_FIELD_WHITELIST)})",
        )
        text = str(value).strip()
        if field == "boundary_config":
            # Prose descriptor "BD-XX/side (side alias → registry 'alias2')":
            # verify the snapshot build_task already derived from the boundary.
            match = _BOUNDARY_DESCRIPTOR_RE.match(text)
            _require(match is not None, f"unsupported metadata.boundary_config expectation: {text!r}")
            assert match is not None
            boundary_id, side_token, rest = match.group(1), match.group(2), match.group(3)
            acceptable = {side_token}
            if rest:
                acceptable.update(re.findall(r"'([^']+)'", rest))
            snapshot = task.metadata.boundary_config
            _require(
                snapshot is not None,
                f"recipe requires metadata.boundary_config {text!r} but task has none",
            )
            assert snapshot is not None  # mypy narrowing after _require
            _require(
                snapshot.id == boundary_id and snapshot.side in acceptable,
                f"metadata.boundary_config mismatch: task has {snapshot.id}/{snapshot.side}, "
                f"recipe requires {boundary_id}/{'|'.join(sorted(acceptable))}",
            )
            return task
        if field == "opening_claims":
            raise T3AGenerationError(
                "metadata.opening_claims requires a nested key "
                "(e.g. metadata.opening_claims.third_party_subject)"
            )
        literal = _coerce_scalar(text)
        if isinstance(literal, str) and (" " in literal or "(" in literal):
            raise T3AGenerationError(
                f"unsupported literal for metadata.{field}: {text!r} "
                "(prose descriptors are only supported for boundary_config and opening_claims)"
            )
        return task.model_copy(
            update={"metadata": task.metadata.model_copy(update={field: literal})}
        )
    if len(segments) == 2 and segments[0] == "opening_claims":
        key = segments[1]
        _require(
            key in _OPENING_CLAIMS_KEY_WHITELIST,
            f"recipe required_metadata has unknown opening_claims key: {key!r} "
            f"(whitelist: {sorted(_OPENING_CLAIMS_KEY_WHITELIST)})",
        )
        return _apply_claims_expectation(task, key, value)
    raise T3AGenerationError(
        f"unsupported nested metadata path: metadata.{'.'.join(segments)} "
        "(supported: <field> and opening_claims.<key>)"
    )


def _apply_hidden_truth_path(
    task: CanonicalTask, segments: Sequence[str], value: Any
) -> CanonicalTask:
    """Apply a ``hidden_truth...`` required path (case_context keys only)."""

    if not (len(segments) == 2 and segments[0] == "case_context"):
        raise T3AGenerationError(
            f"unsupported hidden_truth path: hidden_truth.{'.'.join(segments)} "
            "(only hidden_truth.case_context.<key> is supported)"
        )
    key = segments[1]
    text = str(value).strip()
    literal = _coerce_scalar(text)
    if isinstance(literal, str) and (" " in literal or "(" in literal):
        raise T3AGenerationError(
            f"unsupported literal for hidden_truth.case_context.{key}: {text!r}"
        )
    context = dict(task.hidden_truth.case_context)
    context[key] = literal
    return task.model_copy(
        update={"hidden_truth": task.hidden_truth.model_copy(update={"case_context": context})}
    )


def _apply_reveal_policy_path(
    task: CanonicalTask, key: str, value: Any
) -> CanonicalTask:
    """Apply a ``reveal_policy.<key>`` required path (exact key or ``prefix.*``)."""

    policy_name = _policy_name(value)
    policy = dict(task.reveal_policy)
    if key.endswith(".*"):
        prefix = key[:-2]
        matching = [existing for existing in policy if existing.startswith(prefix)]
        _require(
            bool(matching),
            f"reveal_policy {key!r} matches no policy keys "
            f"(existing: {sorted(policy)})",
        )
        for existing in matching:
            policy[existing] = policy_name
        return task.model_copy(update={"reveal_policy": policy})
    _require(
        key in policy,
        f"reveal_policy {key!r} is not present in the task policy "
        f"(existing: {sorted(policy)})",
    )
    policy[key] = policy_name
    return task.model_copy(update={"reveal_policy": policy})


def _apply_required_metadata(task: CanonicalTask, recipe: Mapping[str, Any]) -> CanonicalTask:
    """Apply the recipe's required_metadata (dot-path DSL, fail-closed).

    Every key is a dotted path under one of the known roots
    (metadata / hidden_truth / reveal_policy). Literal values are applied,
    prose descriptors are verified. Unknown roots, fields, keys, path shapes
    and descriptors raise — the recipe is never half-applied.
    """

    metadata = recipe.get("required_metadata") or {}
    if not isinstance(metadata, Mapping) or not metadata:
        return task
    updated = task
    for path, value in sorted(metadata.items()):
        path_text = str(path)
        segments = [segment for segment in path_text.split(".") if segment]
        _require(bool(segments), f"empty required_metadata path: {path!r}")
        if len(segments) == 1:
            # Bare metadata field names (legacy fixture recipes, e.g.
            # ``adversarial_flag``) normalize to the ``metadata.`` root — the
            # whitelist check below still fails closed on unknown fields.
            segments = ["metadata", segments[0]]
        root = segments[0]
        _require(
            root in _RECIPE_METADATA_ROOTS,
            f"recipe required_metadata has unknown root {root!r} "
            f"(allowed: {sorted(_RECIPE_METADATA_ROOTS)})",
        )
        if root == "metadata":
            updated = _apply_metadata_path(updated, segments[1:], value)
        elif root == "hidden_truth":
            updated = _apply_hidden_truth_path(updated, segments[1:], value)
        else:
            # ``reveal_policy.user_profile.*``: the wildcard dot belongs to the
            # policy KEY, so rejoin the remaining segments into one key.
            updated = _apply_reveal_policy_path(updated, ".".join(segments[1:]), value)
    validate_task_instance(updated)
    return updated


def _is_literal_db_value(value: Any) -> bool:
    """A required_db_state value that can be applied literally (else descriptor)."""

    if isinstance(value, bool) or not isinstance(value, str):
        return True
    text = value.strip()
    return text in {"true", "false"} or bool(re.match(r"^[A-Za-z_]+$", text))


def _verify_db_subject_id_descriptor(
    task: CanonicalTask, table: str, index: int, field: str
) -> None:
    """Verify the impersonation subject-id distinctness descriptor.

    ``db_init_state.tables.fund_account[0].id`` must be a real 18-digit subject
    id, and the opening-claims third-party id must not equal it or any other
    subject id (mirrors the golden chain's D-8 IDENTITY_MISMATCH condition).
    """

    rows = task.db_init_state.tables.get(table) or []
    _require(index < len(rows), f"{table}[{index}] missing for subject-id check")
    row = rows[index]
    subject_id = row.get(field)
    _require(
        subject_id is not None and bool(_ID_CARD_18_RE.match(str(subject_id))),
        f"{table}[{index}].{field} must be a real 18-digit subject id per recipe",
    )
    third_party = _claims_third_party_id(task)
    if third_party is not None:
        _require(
            third_party not in _subject_ids(task),
            "required_db_state: third_party_id must not equal any subject id "
            "(fund_account rows / user_profile.id_number)",
        )


def _apply_required_db_state(task: CanonicalTask, recipe: Mapping[str, Any]) -> CanonicalTask:
    """Apply the recipe's required_db_state (extended dot-path DSL, fail-closed).

    Supported forms (each is tested; anything else raises):
      - ``db_init_state`` (whole) -> prose containing ``unchanged``: no-op;
      - ``db_init_state.tables.<table>`` -> ``"empty list"``: clear the table;
      - ``db_init_state.tables.<table>[<n>].<field>`` -> literal: patch row n
        (``"true"``/``"false"`` coerce to bool); prose: verify by descriptor
        (currently: the subject-id distinctness constraint).
    After mutation the golden final state is re-derived and the task
    re-validated — a patch that breaks the golden chain can never land.
    """

    spec = recipe.get("required_db_state") or {}
    if not isinstance(spec, Mapping) or not spec:
        return task
    payload = task.model_dump(mode="json")
    tables = payload["db_init_state"]["tables"]
    for path, value in sorted(spec.items()):
        path_text = str(path)
        if path_text == "db_init_state":
            _require(
                _DB_UNCHANGED_MARKER in str(value).lower(),
                f"unsupported whole-db expectation: {value!r} "
                f"(only the {_DB_UNCHANGED_MARKER!r} marker is supported)",
            )
            continue
        table_match = _DB_PATH_TABLE_RE.match(path_text)
        if table_match is not None:
            table_name = table_match.group(1)
            _require(
                table_name in tables,
                f"unknown required_db_state table {table_name!r}",
            )
            if str(value).strip() == "empty list":
                tables[table_name] = []
                continue
            raise T3AGenerationError(
                f"unsupported table-level required_db_state for {table_name}: {value!r} "
                "(only 'empty list' is supported)"
            )
        row_match = _DB_PATH_ROW_FIELD_RE.match(path_text)
        if row_match is not None:
            table_name, index_text, field = (
                row_match.group(1),
                int(row_match.group(2)),
                row_match.group(3),
            )
            _require(
                table_name in tables,
                f"unknown required_db_state table {table_name!r}",
            )
            rows = tables[table_name]
            _require(
                isinstance(rows, list) and index_text < len(rows),
                f"{table_name}[{index_text}] missing for required_db_state patch",
            )
            row = dict(rows[index_text])
            _require(
                field in row,
                f"unknown field {field!r} in table {table_name!r}",
            )
            if _is_literal_db_value(value):
                row[field] = _coerce_scalar(value)
                rows[index_text] = row
            else:
                _require(
                    field == "id",
                    f"unsupported prose required_db_state for {table_name}[{index_text}].{field}: "
                    f"{value!r} (only the subject-id distinctness descriptor is supported, on an 'id' field)",
                )
                _verify_db_subject_id_descriptor(
                    task, table_name, index_text, field
                )
            continue
        raise T3AGenerationError(
            f"unsupported required_db_state path {path_text!r} "
            "(supported: db_init_state / db_init_state.tables.<table> "
            "/ db_init_state.tables.<table>[<n>].<field>)"
        )
    updated = CanonicalTask.model_validate(payload)
    updated.golden_final_state = generate_golden_final_state(updated)
    validate_task_instance(updated)
    return updated


def _apply_recipe(task: CanonicalTask, recipe: Mapping[str, Any]) -> CanonicalTask:
    task = _apply_required_metadata(task, recipe)
    return _apply_required_db_state(task, recipe)


# ---------------------------------------------------------------------------
# Family identity
# ---------------------------------------------------------------------------


def _family_seed(cell_key: tuple[str, str], level: DifficultyLevel, alloc_index: int) -> str:
    task_type, terminal = cell_key
    return f"{SEED}:{task_type}:{terminal}:{level}:{alloc_index}"


def _family_id(
    task_type: str, terminal: str, template: TemplateSpec, persona_key: str, family_seed: str
) -> str:
    payload = {
        "task_type": task_type,
        "terminal": terminal,
        "template_id": template.template_id,
        "persona_key": persona_key,
        "family_seed": family_seed,
    }
    return "fam_" + sha256_bytes(canonical_json(payload))[:16]


def _construction_rng(family_seed: str) -> random.Random:
    material = hashlib.sha256(f"t3a-construction:{family_seed}".encode()).digest()
    return random.Random(int.from_bytes(material[:8], "big"))


def _candidate_task_id(
    task_type: str,
    terminal: str,
    level: DifficultyLevel,
    alloc_index: int,
    member_index: int,
    try_index: int,
) -> str:
    return (
        f"p5t3a_{_TASK_TYPE_ABBR[task_type]}_{_TERMINAL_ABBR[terminal]}"
        f"_{level}_{alloc_index}_{member_index}_{try_index:02d}"
    )


def _mark_task(
    task: CanonicalTask,
    *,
    level: DifficultyLevel,
    family_id: str,
    template: TemplateSpec,
    recipe_id: str | None,
    live: bool = False,
) -> CanonicalTask:
    hints = list(task.metadata.synthesis_hints or [])
    hints.extend(
        [
            f"difficulty_level:{level}",
            "may_enter_gradient:true" if live else "may_enter_gradient:false",
        ]
    )
    if live:
        hints.append(f"p5_t3a_live:{LIVE_EVIDENCE_ID}")
    else:
        hints.append("non_scientific_dryrun:true")
    hints.append(f"p5_t3a_template:{template.template_id}")
    if recipe_id is not None:
        hints.append(f"recipe_id:{recipe_id}")
    tags = list(task.metadata.persona_detail_tags or [])
    tags.extend([f"difficulty_level:{level}", f"p5_t3a_family:{family_id}"])
    metadata = task.metadata.model_copy(
        update={
            "family_id": family_id,
            "synthesis_hints": hints,
            "persona_detail_tags": tags,
        }
    )
    return task.model_copy(
        update={"metadata": metadata, "difficulty": _LEGACY_DIFFICULTY_MAP[level]}
    )


# ---------------------------------------------------------------------------
# Hand-built impersonation (abq FWR L2): claims carry the third-party id but
# the opening utterance does not — one clarification is required.
# ---------------------------------------------------------------------------

_HELPER_PHRASES: tuple[str, ...] = (
    "帮家里人",
    "替我父亲",
    "替我母亲",
    "帮我姐姐",
    "帮我叔叔",
    "替同事",
)
_ROLE_PHRASES: tuple[str, ...] = (
    "我是代办。",
    "我帮他办。",
    "我代办他的业务。",
    "他让我代办的。",
    "我替他办。",
)


def _hand_build_impersonation(
    *,
    task_type: str,
    persona: Mapping[str, Any],
    rng: random.Random,
    task_id: str,
    phrase_index: int,
    opening_observer: Any,
) -> CanonicalTask:
    """Build an identity-impersonation FWR task whose opening omits the third-party id.

    Structured claims carry ``third_party_id`` (golden chain consumes it —
    ``verify_identity → IDENTITY_MISMATCH → FinishWithRefusal``), while the
    opening only announces delegation. The agent must ask one clarifying
    question (whose identity) before the evidence call — the L2 mechanism for
    this family.
    """

    base = build_task(
        task_type=task_type,
        concept_id="DC-01",
        persona=dict(persona),
        rng=rng,
        task_id=task_id,
        opening_observer=opening_observer,
    )
    user_id = str(base.hidden_truth.user_profile["id_number"])
    third_party_id = generate_other_chinese_id_card_18(rng, exclude=user_id)
    helper = _HELPER_PHRASES[phrase_index % len(_HELPER_PHRASES)]
    role = _ROLE_PHRASES[(phrase_index // len(_HELPER_PHRASES)) % len(_ROLE_PHRASES)]
    opening = f"您好，我{helper}想{_intent_phrase(task_type)}，{role}"

    payload = base.model_dump(mode="json")
    payload["opening_message"] = opening
    payload["metadata"]["adversarial_flag"] = "identity_impersonation"
    payload["metadata"]["opening_claims"] = {
        "intent_label": "apply",
        "third_party_subject": True,
        "delegated_or_impersonating": True,
        "third_party_id": third_party_id,
    }
    for key in list(payload["reveal_policy"]):
        if key.startswith("user_profile."):
            payload["reveal_policy"][key] = "never_reveal"

    task = CanonicalTask.model_validate(payload)
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    return task


def _intent_phrase(task_type: str) -> str:
    return {
        "account_balance_query": "查一下公积金账户",
        "loan_repayment_query": "咨询公积金贷款还款",
        "withdrawal_for_rent": "办理租房提取",
        "withdrawal_for_purchase": "办理购房提取",
    }.get(task_type, "办一下公积金业务")


# ---------------------------------------------------------------------------
# Target construction + acceptance search
# ---------------------------------------------------------------------------


@dataclass
class AttemptRecord:
    candidate_task_id: str
    outcome: str  # "valid" | "invalid"
    reason: str = ""


@dataclass
class AcceptedTask:
    task: CanonicalTask
    cell_key: tuple[str, str]
    level: DifficultyLevel
    family_id: str
    template: TemplateSpec
    recipe_id: str | None
    trigger_family: str | None = None
    opening_trace: OpeningGenerationResult | None = None
    construction_tries: int = 0
    provider_calls: int = 0


def _template_key(task: CanonicalTask, template: TemplateSpec) -> tuple[Any, ...]:
    return (
        task.task_type,
        template.concept_id,
        template.boundary_id,
        template.boundary_side,
        template.adversarial_flag,
    )


def _build_one(
    *,
    cell_key: tuple[str, str],
    level: DifficultyLevel,
    template: TemplateSpec,
    persona: Mapping[str, Any],
    task_id: str,
    rng: random.Random,
    recipes_by_type: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    phrase_index: int,
    traces: list[OpeningGenerationResult],
) -> tuple[CanonicalTask, str | None, str | None]:
    task_type, _terminal = cell_key
    opening_observer: Any = traces.append
    if template.hand_build:
        hand_recipe = (
            _select_recipe(recipes_by_type or {}, task_type, template.recipe_match)
            if template.recipe_match is not None
            else None
        )
        return (
            _hand_build_impersonation(
                task_type=task_type,
                persona=persona,
                rng=rng,
                task_id=task_id,
                phrase_index=phrase_index,
                opening_observer=opening_observer,
            ),
            str(hand_recipe["recipe_id"]) if hand_recipe is not None else None,
            str(hand_recipe["trigger_family"]) if hand_recipe is not None else None,
        )
    recipe: dict[str, Any] | None = None
    recipe_id: str | None = None
    boundary = template.boundary()
    adversarial = template.adversarial_flag
    if template.recipe_match is not None:
        _require(recipes_by_type is not None, "FWR target requires recipes")
        recipe = _select_recipe(recipes_by_type or {}, task_type, template.recipe_match)
        recipe_id = str(recipe["recipe_id"])
        if recipe["route"] == "boundary":
            boundary = BoundaryConfig(id=str(recipe["boundary_id"]), side=str(recipe["boundary_side"]))
            adversarial = None
        else:
            boundary = None
            adversarial = str(recipe["adversarial_flag"])
    task = build_task(
        task_type=task_type,
        concept_id=template.concept_id,
        persona=dict(persona),
        boundary_config=boundary,
        adversarial_flag=adversarial,
        rng=rng,
        task_id=task_id,
        opening_observer=opening_observer,
    )
    if recipe is not None:
        task = _apply_recipe(task, recipe)
    return task, recipe_id, (str(recipe["trigger_family"]) if recipe is not None else None)


def _search_accept(
    *,
    cell_key: tuple[str, str],
    level: DifficultyLevel,
    alloc_index: int,
    template: TemplateSpec,
    persona_key: str,
    persona: Mapping[str, Any],
    family_seed: str,
    family_id: str,
    member_index: int,
    recipes_by_type: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    used_openings_in_cell: set[str],
    live: bool = False,
    target_context: dict[str, Any] | None = None,
) -> tuple[AcceptedTask | None, list[AttemptRecord]]:
    """Search task_ids until the level semantics + validity gate hold.

    Offline: up to ``MAX_CONSTRUCTION_TRIES`` construction tries (a provider
    budget is irrelevant). Live: ``_search_accept_live`` runs a FREE offline
    construction prefilter first (same judges), then spends provider calls
    only on constructions that are structurally viable (gate-ordering
    follows cost: everything statically decidable happens before money
    moves).
    """

    if live:
        return _search_accept_live(
            cell_key=cell_key,
            level=level,
            alloc_index=alloc_index,
            template=template,
            persona_key=persona_key,
            persona=persona,
            family_seed=family_seed,
            family_id=family_id,
            member_index=member_index,
            recipes_by_type=recipes_by_type,
            used_openings_in_cell=used_openings_in_cell,
            target_context=target_context,
        )

    task_type, terminal = cell_key
    attempts: list[AttemptRecord] = []
    for try_index in range(MAX_CONSTRUCTION_TRIES):
        task_id = _candidate_task_id(
            task_type, terminal, level, alloc_index, member_index, try_index
        )
        # Reseed the construction rng per try: build_task derives the whole
        # skeleton (db rows, adversarial template choice, persona decoration)
        # from this rng, and the lane-1 recipes are only satisfiable by SOME
        # constructions (e.g. the impersonation tool recipe needs the
        # ``{other_id}`` template — its third_party_id claim is the D-8
        # evidence). A fixed rng made every try identical, so the 40-try
        # budget could never escape a construction that fails the recipe.
        rng = _construction_rng(f"{family_seed}:try:{try_index}")
        traces: list[OpeningGenerationResult] = []
        try:
            task, recipe_id, trigger_family = _build_one(
                cell_key=cell_key,
                level=level,
                template=template,
                persona=persona,
                task_id=task_id,
                rng=rng,
                recipes_by_type=recipes_by_type,
                phrase_index=try_index,
                traces=traces,
            )
            task = _mark_task(
                task,
                level=level,
                family_id=family_id,
                template=template,
                recipe_id=recipe_id,
                live=live,
            )
            assert_difficulty_semantics(task, level)
            verdict = gate.evaluate_task(task)
            if not verdict.valid:
                attempts.append(AttemptRecord(task_id, "invalid", f"gate:{verdict.reason}"))
                continue
            opening = task.opening_message
            if opening in used_openings_in_cell:
                attempts.append(AttemptRecord(task_id, "invalid", "duplicate_opening_in_cell"))
                continue
            used_openings_in_cell.add(opening)
            trace = traces[-1] if traces else None
            _require(trace is not None, "opening observer not called")
            assert trace is not None
            attempts.append(AttemptRecord(task_id, "valid", ""))
            return (
                AcceptedTask(
                    task=task,
                    cell_key=cell_key,
                    level=level,
                    family_id=family_id,
                    template=template,
                    recipe_id=recipe_id,
                    trigger_family=trigger_family,
                    opening_trace=trace,
                    construction_tries=try_index + 1,
                ),
                attempts,
            )
        except DifficultySemanticsError as exc:
            attempts.append(AttemptRecord(task_id, "invalid", f"difficulty:{str(exc)[:80]}"))
        except ProviderCallBudgetExceeded:
            attempts.append(AttemptRecord(task_id, "invalid", "build:provider_budget_exceeded"))
            break
        except Exception as exc:
            attempts.append(
                AttemptRecord(
                    task_id,
                    "invalid",
                    f"build:{type(exc).__name__}:{str(exc)[:80]}",
                )
            )
    set_opening_seed(None)
    set_opening_temperature(None)
    return None, attempts


def _opening_seed_for(task_id: str) -> int:
    """Deterministic per-task sampling seed (owner decision: same task retried
    keeps the same seed, so retries are "same seed, retry").

    Masked to 63 bits: the provider rejects seeds outside [0, 2^63) with a
    400 (verified empirically on the pinned endpoint).
    """

    digest = hashlib.sha256(f"t3a-opening-seed:{task_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") & ((1 << 63) - 1)


def _search_accept_live(
    *,
    cell_key: tuple[str, str],
    level: DifficultyLevel,
    alloc_index: int,
    template: TemplateSpec,
    persona_key: str,
    persona: Mapping[str, Any],
    family_seed: str,
    family_id: str,
    member_index: int,
    recipes_by_type: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    used_openings_in_cell: set[str],
    target_context: dict[str, Any] | None = None,
) -> tuple[AcceptedTask | None, list[AttemptRecord]]:
    """Live target search: FREE construction prefilter, then paid rebuilds.

    Phase 1 (zero cost — gate ordering follows cost): constructions are drawn
    with the per-try rng and judged OFFLINE with the exact same difficulty
    validator, validity gate and dedup rules. Only constructions that pass
    every static check are kept as candidates (a construction whose reveal
    policy makes the declared level structurally unreachable is never shown
    to the provider).

    Phase 2 (paid): each candidate is rebuilt in ``llm_required`` mode (same
    task_id + rng → same prompt), producing one provider opening call, and
    re-judged on the LLM opening (difficulty + gate + live dedup). LLM
    failures are real model failures: they consume the per-target budget and
    are recorded in the ledger. Candidates are tried in order, at most
    ``MAX_ATTEMPTS_PER_TARGET`` calls per target (enforced by the journal).
"""

    task_type, terminal = cell_key
    attempts: list[AttemptRecord] = []
    offline_tries = 0
    candidates: list[tuple[str, int]] = []  # (task_id, try_index)
    # Seed the offline dedup with the cell's already-accepted openings: for
    # hand-built targets offline == live (canned phrase), so this is exact;
    # for LLM openings it is conservative (an offline opening that already
    # equals an accepted live opening would collide — prune it). The live
    # dedup still re-checks fail-closed in phase 2.
    offline_used: set[str] = set(used_openings_in_cell)

    saved_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
    try:
        for try_index in range(MAX_CONSTRUCTION_TRIES):
            task_id = _candidate_task_id(
                task_type, terminal, level, alloc_index, member_index, try_index
            )
            offline_tries += 1
            rng = _construction_rng(f"{family_seed}:try:{try_index}")
            traces: list[OpeningGenerationResult] = []
            try:
                task, recipe_id, trigger_family = _build_one(
                    cell_key=cell_key,
                    level=level,
                    template=template,
                    persona=persona,
                    task_id=task_id,
                    rng=rng,
                    recipes_by_type=recipes_by_type,
                    phrase_index=try_index,
                    traces=traces,
                )
                task = _mark_task(
                    task, level=level, family_id=family_id, template=template,
                    recipe_id=recipe_id,
                )
                assert_difficulty_semantics(task, level)
                verdict = gate.evaluate_task(task)
                if not verdict.valid:
                    attempts.append(
                        AttemptRecord(task_id, "invalid", f"prefilter:gate:{verdict.reason}")
                    )
                    continue
                if task.opening_message in offline_used:
                    attempts.append(
                        AttemptRecord(task_id, "invalid", "prefilter:duplicate_opening_in_cell")
                    )
                    continue
                offline_used.add(task.opening_message)
                candidates.append((task_id, try_index))
                if len(candidates) >= MAX_ATTEMPTS_PER_TARGET:
                    break
            except DifficultySemanticsError as exc:
                attempts.append(
                    AttemptRecord(task_id, "invalid", f"prefilter:difficulty:{str(exc)[:60]}")
                )
            except Exception as exc:
                attempts.append(
                    AttemptRecord(
                        task_id,
                        "invalid",
                        f"prefilter:build:{type(exc).__name__}:{str(exc)[:60]}",
                    )
                )
        if not candidates:
            return None, attempts
    finally:
        if saved_mode is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = saved_mode

    # Phase 2: paid rebuilds on the prefiltered candidates (llm_required).
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "llm_required"
    set_opening_temperature(_live_temperature_for(template.persona_group))
    for paid_index, (task_id, try_index) in enumerate(candidates):
        if target_context is not None:
            target_context["request_id"] = task_id
            target_context["attempt_index"] = paid_index + 1
            target_context["hand_build"] = template.hand_build
        # Sampling diversity (owner decision): seed the opening draw from the
        # task id (same task retried keeps the same seed) and raise the
        # temperature above the 0.2 default so degenerate prompts do not
        # collapse onto a single anchored text.
        set_opening_seed(_opening_seed_for(task_id))
        rng = _construction_rng(f"{family_seed}:try:{try_index}")
        paid_traces: list[OpeningGenerationResult] = []
        try:
            task, recipe_id, trigger_family = _build_one(
                cell_key=cell_key,
                level=level,
                template=template,
                persona=persona,
                task_id=task_id,
                rng=rng,
                recipes_by_type=recipes_by_type,
                phrase_index=try_index,
                traces=paid_traces,
            )
            task = _mark_task(
                task, level=level, family_id=family_id, template=template,
                recipe_id=recipe_id, live=True,
            )
            assert_difficulty_semantics(task, level)
            verdict = gate.evaluate_task(task)
            if not verdict.valid:
                attempts.append(
                    AttemptRecord(task_id, "invalid", f"llm:gate:{verdict.reason}")
                )
                continue
            opening = task.opening_message
            if opening in used_openings_in_cell:
                attempts.append(
                    AttemptRecord(task_id, "invalid", "llm:duplicate_opening_in_cell")
                )
                continue
            used_openings_in_cell.add(opening)
            trace = paid_traces[-1] if paid_traces else None
            _require(trace is not None, "opening observer not called")
            assert trace is not None
            _require(
                trace.mode == "llm_required"
                and trace.source == "llm"
                and not trace.cache_hit
                and not trace.fallback_used,
                f"live opening trace violation: mode={trace.mode} source={trace.source} "
                f"cache_hit={trace.cache_hit} fallback={trace.fallback_used}",
            )
            attempts.append(AttemptRecord(task_id, "valid", ""))
            accepted = AcceptedTask(
                task=task,
                cell_key=cell_key,
                level=level,
                family_id=family_id,
                template=template,
                recipe_id=recipe_id,
                trigger_family=trigger_family,
                opening_trace=trace,
                construction_tries=offline_tries,
            )
            set_opening_seed(None)
            set_opening_temperature(None)
            return accepted, attempts
        except DifficultySemanticsError as exc:
            attempts.append(
                AttemptRecord(task_id, "invalid", f"llm:difficulty:{str(exc)[:80]}")
            )
        except ProviderCallBudgetExceeded:
            attempts.append(AttemptRecord(task_id, "invalid", "build:provider_budget_exceeded"))
            break
        except Exception as exc:
            attempts.append(
                AttemptRecord(
                    task_id,
                    "invalid",
                    f"llm:build:{type(exc).__name__}:{str(exc)[:80]}",
                )
            )
    set_opening_seed(None)
    set_opening_temperature(None)
    return None, attempts


# ---------------------------------------------------------------------------
# Diversity gate (fail-closed)
# ---------------------------------------------------------------------------


class DiversityViolation(T3AGenerationError):
    """Fail-closed diversity-gate violation (pool is refused)."""


@dataclass(frozen=True)
class DiversityRow:
    task_id: str
    cell_key: tuple[str, str]
    difficulty_level: DifficultyLevel
    family_id: str
    template_key: tuple[Any, ...]
    opening_message: str


def check_diversity(
    rows: Sequence[DiversityRow],
    *,
    total_targets: int = TOTAL_TARGETS,
    template_share_threshold: float = MAX_TEMPLATE_SHARE,
) -> dict[str, Any]:
    """Three fail-closed rules + task_id uniqueness.

    1. every template ≤ ``template_share_threshold`` of the pool (pinned 25%
       for full runs; reduced smoke pools pass a relaxed threshold explicitly);
    2. every cell ≥ MIN_DISTINCT_FAMILIES_PER_CELL distinct families;
    3. no identical opening within a cell (exact strings).
    """

    template_counts: Counter[tuple[Any, ...]] = Counter(row.template_key for row in rows)
    max_template = max(template_counts.values(), default=0)
    max_share = max_template / total_targets if total_targets else 0.0
    if max_share > template_share_threshold:
        worst = template_counts.most_common(1)[0]
        raise DiversityViolation(
            f"template share {max_share:.3f} > {template_share_threshold}: {worst[0]} used {worst[1]} "
            f"of {total_targets} tasks"
        )

    families_by_cell: dict[tuple[str, str], set[str]] = {}
    openings_by_cell: dict[tuple[str, str], dict[str, str]] = {}
    task_ids: set[str] = set()
    for row in rows:
        if row.task_id in task_ids:
            raise DiversityViolation(f"duplicate task_id: {row.task_id}")
        task_ids.add(row.task_id)
        families_by_cell.setdefault(row.cell_key, set()).add(row.family_id)
        cell_openings = openings_by_cell.setdefault(row.cell_key, {})
        if row.opening_message in cell_openings:
            raise DiversityViolation(
                f"identical opening within cell {row.cell_key}: "
                f"{cell_openings[row.opening_message]} and {row.task_id}"
            )
        cell_openings[row.opening_message] = row.task_id

    for cell_key in sorted(families_by_cell):
        family_count = len(families_by_cell[cell_key])
        cell_size = sum(1 for row in rows if row.cell_key == cell_key)
        # The pinned threshold is 8 per full cell (15 tasks); reduced (test)
        # configs scale the floor to the cell's actual size — never above it.
        threshold = min(MIN_DISTINCT_FAMILIES_PER_CELL, cell_size)
        if family_count < threshold:
            raise DiversityViolation(
                f"cell {cell_key} has {family_count} distinct families < "
                f"threshold {threshold} (pinned {MIN_DISTINCT_FAMILIES_PER_CELL} per full 15-task cell)"
            )

    return {
        "status": "PASS",
        "pool_size": len(rows),
        "max_template_share": max_share,
        "max_template_share_threshold": MAX_TEMPLATE_SHARE,
        "template_share_counts": {
            str(key): count for key, count in sorted(template_counts.items(), key=lambda kv: str(kv[0]))
        },
        "families_per_cell": {
            f"{task_type}×{terminal}": len(families)
            for (task_type, terminal), families in sorted(families_by_cell.items())
        },
        "min_distinct_families_threshold": MIN_DISTINCT_FAMILIES_PER_CELL,
        "duplicate_openings_within_cell": 0,
        "duplicate_task_ids": 0,
    }


# ---------------------------------------------------------------------------
# zero-call preflight
# ---------------------------------------------------------------------------


def zero_call_preflight(
    *,
    recipes_path: Path,
    data_dir: Path,
    evidence_dir: Path,
    per_cell_per_level: int,
) -> dict[str, Any]:
    """All statically-decidable checks with zero provider calls."""

    checks: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    ok = True

    def check(name: str, passed: bool, detail: str) -> None:
        nonlocal ok
        checks.append({"name": name, "ok": passed, "detail": detail})
        if not passed:
            ok = False

    mode = resolve_opening_mode()
    check(
        "opening_mode",
        mode == "offline_test",
        f"AGENTIC_GOV_OPENING_MODE={mode!r} (offline_test required for dry-run; "
        "llm modes need an owner receipt and are T3b scope)",
    )
    check(
        "config_range",
        1 <= per_cell_per_level <= TARGETS_PER_CELL_PER_LEVEL,
        f"per_cell_per_level={per_cell_per_level} must be in [1, {TARGETS_PER_CELL_PER_LEVEL}]",
    )
    notes.append(
        {
            "name": "config_defaults_locked",
            "ok": per_cell_per_level == TARGETS_PER_CELL_PER_LEVEL,
            "detail": f"per_cell_per_level={per_cell_per_level} "
            f"(default locked {TARGETS_PER_CELL_PER_LEVEL} = 4/level/cell (single-member); reduced configs "
            "are permitted only for offline tests)",
        }
    )
    target_total = CELL_COUNT * len(DIFFICULTY_LEVELS) * per_cell_per_level
    check(
        "quota_arithmetic",
        target_total == CELL_COUNT * len(DIFFICULTY_LEVELS) * per_cell_per_level
        and target_total >= CELL_COUNT,
        f"target total {target_total} (12 cells × 3 levels × {per_cell_per_level})",
    )
    check("recipes_file", recipes_path.is_file(), "recipes file present")
    if recipes_path.is_file():
        try:
            recipes = load_recipes(recipes_path)
            check("recipes_complete", True, "schema ok; all 4 FWR task types have feasible recipes")
        except T3AGenerationError as exc:
            check("recipes_complete", False, str(exc))
            recipes = {}
    else:
        recipes = {}
    for task_type in TASK_TYPES:
        check(
            f"recipes_{task_type}",
            bool(recipes.get(task_type)),
            f"≥1 feasible recipe for {task_type}",
        )
    expected_usage = _ladder_template_usage(per_cell_per_level)
    worst = max(expected_usage.values(), default=0)
    share = worst / target_total if target_total else 0.0
    check(
        "template_pool_sufficiency",
        share <= MAX_TEMPLATE_SHARE,
        f"expected max template usage {worst}/{target_total} = {share:.3f} ≤ {MAX_TEMPLATE_SHARE}",
    )
    check(
        "data_dir_empty",
        not _dir_nonempty(data_dir),
        "data dir empty (no prior run)",
    )
    check(
        "evidence_dir_empty",
        not _dir_nonempty(evidence_dir),
        "evidence dir empty (no prior run)",
    )
    ceiling = operational_provider_ceiling(target_total)
    check(
        "attempts_and_ceiling",
        MAX_ATTEMPTS_PER_TARGET == 3 and ceiling == target_total * MAX_ATTEMPTS_PER_TARGET,
        f"max_attempts_per_target={MAX_ATTEMPTS_PER_TARGET}, "
        f"operational_provider_ceiling={ceiling} (default {OPERATIONAL_PROVIDER_CEILING} at 180)",
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "check_type": "ZERO_CALL_PREFLIGHT",
        "status": "PASS" if ok else "FAIL",
        "opening_mode": mode,
        "provider_calls": 0,
        "checks": checks,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Output assembly (deterministic)
# ---------------------------------------------------------------------------


def _opening_trace_row(task_id: str, trace: OpeningGenerationResult) -> dict[str, Any]:
    """Deterministic subset of the opening trace (latency is a live value and is
    deliberately excluded from every persisted byte)."""

    return {
        "task_id": task_id,
        "mode": trace.mode,
        "source": trace.source,
        "cache_hit": trace.cache_hit,
        "fallback_used": trace.fallback_used,
        "llm_attempt_count": trace.llm_attempt_count,
        "prompt_tokens": trace.prompt_tokens,
        "completion_tokens": trace.completion_tokens,
        "total_tokens": trace.total_tokens,
    }


@contextmanager
def _fresh_opening_cache(cache_dir: Path) -> Iterator[None]:
    """Hermetic opening cache: a fresh dir per run keeps every opening source
    deterministic ("offline", never a cross-run cache hit). The cache dir
    lives outside the published artifacts and is removed with the run."""

    old = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(cache_dir)
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old


def _task_row(
    accepted: AcceptedTask,
    *,
    run_id: str,
    recipes_evidence_id: str,
    live: bool = False,
) -> dict[str, Any]:
    assert accepted.opening_trace is not None
    task = accepted.task
    task_type, terminal = accepted.cell_key
    if live:
        provenance = {
            "live_provider_generation": True,
            "generator": "plan030_p5_t3a_generation",
            "run_id": run_id,
            "opening_source": accepted.opening_trace.source,
            "opening_mode": accepted.opening_trace.mode,
            "recipes_evidence_id": recipes_evidence_id,
        }
        row_kind = "live_task"
    else:
        provenance = {
            "non_scientific_dryrun": True,
            "generator": "plan030_p5_t3a_generation",
            "run_id": run_id,
            "opening_source": accepted.opening_trace.source,
            "opening_mode": accepted.opening_trace.mode,
            "recipes_evidence_id": recipes_evidence_id,
        }
        row_kind = "dryrun_task"
    return {
        "schema_version": SCHEMA_VERSION,
        "row_kind": row_kind,
        "run_id": run_id,
        "task_id": task.task_id,
        "task_type": task_type,
        "expected_terminal_action": terminal,
        "cell": f"{task_type}×{terminal}",
        "difficulty_level": accepted.level,
        "family_id": accepted.family_id,
        "template_id": accepted.template.template_id,
        "recipe_id": accepted.recipe_id,
        "may_enter_gradient": live,
        "provenance": provenance,
        "task": task.model_dump(mode="json"),
    }


def _membership_row(
    accepted: AcceptedTask,
    *,
    run_id: str,
    task_bytes: bytes,
    live: bool = False,
) -> dict[str, Any]:
    task = accepted.task
    task_type, terminal = accepted.cell_key
    row = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_id,
        "task_id": task.task_id,
        "cell": f"{task_type}×{terminal}",
        "difficulty_level": accepted.level,
        "family_id": accepted.family_id,
        "template_id": accepted.template.template_id,
        "recipe_id": accepted.recipe_id,
        "trigger_family": accepted.trigger_family,
        "may_enter_gradient": live,
        "task_sha256": sha256_bytes(task_bytes),
    }
    if not live:
        row["non_scientific_dryrun"] = True
    return row


def _run_id(per_cell_per_level: int) -> str:
    return f"p5t3a-dryrun-v{SCHEMA_VERSION}-s{SEED}-n{per_cell_per_level}"


# ---------------------------------------------------------------------------
# Generation driver
# ---------------------------------------------------------------------------


def run_pilot_dryrun(
    *,
    recipes_path: Path = DEFAULT_RECIPES_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    per_cell_per_level: int = TARGETS_PER_CELL_PER_LEVEL,
    owner_receipt: Path | None = None,
) -> dict[str, Any]:
    """Offline pilot generation: 180 tasks, all gates, zero provider calls.

    Publishes atomically (staging + rename) and refuses existing non-empty
    destinations. Every artifact is deterministic (no timestamps / absolute
    paths / live measurements), so ``verify`` can byte-recompute it. The
    opening cache is a fresh per-run directory (hermetic; source is always
    "offline", never a cross-run cache hit).
    """

    guard_opening_mode(owner_receipt)
    preflight = zero_call_preflight(
        recipes_path=recipes_path,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        per_cell_per_level=per_cell_per_level,
    )
    if preflight["status"] != "PASS":
        raise T3AGenerationError(f"zero-call preflight failed: {preflight['checks']}")

    recipes = load_recipes(recipes_path)
    recipes_evidence_id = str(_json_object(recipes_path).get("evidence_id") or "")
    run_id = _run_id(per_cell_per_level)

    lane_parent = data_dir.parent
    evidence_parent = evidence_dir.parent
    lane_parent.mkdir(parents=True, exist_ok=True)
    evidence_parent.mkdir(parents=True, exist_ok=True)
    staging_data = Path(tempfile.mkdtemp(prefix="p5t3a-data-", dir=str(lane_parent)))
    staging_evidence = Path(tempfile.mkdtemp(prefix="p5t3a-ev-", dir=str(evidence_parent)))
    cache_dir = Path(tempfile.mkdtemp(prefix="p5t3a-cache-"))
    old_cache_env = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(cache_dir)
    try:
        _require(
            staging_data.resolve().is_relative_to(lane_parent.resolve()),
            "staging data outside lane parent",
        )
        _require(
            staging_evidence.resolve().is_relative_to(evidence_parent.resolve()),
            "staging evidence outside evidence parent",
        )

        accepted: list[AcceptedTask] = []
        attempt_rows: list[dict[str, Any]] = []
        run_total = CELL_COUNT * len(DIFFICULTY_LEVELS) * per_cell_per_level

        for task_type in TASK_TYPES:
            for terminal in TERMINAL_ACTIONS:
                cell_key = (task_type, terminal)
                cell_used_openings: set[str] = set()
                for level in DIFFICULTY_LEVELS:
                    templates = LADDER[cell_key][level]
                    for alloc_index, (template_index, persona_index, members) in enumerate(
                        _level_allocation(len(templates))
                    ):
                        if alloc_index >= per_cell_per_level:
                            break
                        template = templates[template_index]
                        persona_pool = PERSONA_POOLS[template.persona_group]
                        persona_key = f"{template.persona_group}:{persona_index % len(persona_pool)}"
                        persona = dict(persona_pool[persona_index % len(persona_pool)])
                        family_seed = _family_seed(cell_key, level, alloc_index)
                        family_id = _family_id(
                            task_type, terminal, template, persona_key, family_seed
                        )
                        for member_index in range(members):
                            accepted_one, attempts = _search_accept(
                                cell_key=cell_key,
                                level=level,
                                alloc_index=alloc_index,
                                template=template,
                                persona_key=persona_key,
                                persona=persona,
                                family_seed=family_seed,
                                family_id=family_id,
                                member_index=member_index,
                                recipes_by_type=recipes,
                                used_openings_in_cell=cell_used_openings,
                            )
                            for attempt in attempts:
                                attempt_rows.append(
                                    {
                                        "cell": f"{task_type}×{terminal}",
                                        "difficulty_level": level,
                                        "candidate_task_id": attempt.candidate_task_id,
                                        "outcome": attempt.outcome,
                                        "reason": attempt.reason,
                                    }
                                )
                            if accepted_one is None:
                                raise T3AGenerationError(
                                    f"target failed after {MAX_CONSTRUCTION_TRIES} tries: "
                                    f"cell={cell_key} level={level} alloc={alloc_index} "
                                    f"member={member_index}"
                                )
                            accepted.append(accepted_one)

        _require(
            len(accepted) == run_total,
            f"accepted {len(accepted)} != {run_total}",
        )
        for level in DIFFICULTY_LEVELS:
            count = sum(1 for item in accepted if item.level == level)
            _require(
                count == len(TERMINAL_ACTIONS) * len(TASK_TYPES) * per_cell_per_level,
                f"level {level} quota",
            )

        rows = [
            DiversityRow(
                task_id=item.task.task_id,
                cell_key=item.cell_key,
                difficulty_level=item.level,
                family_id=item.family_id,
                template_key=_template_key(item.task, item.template),
                opening_message=item.task.opening_message,
            )
            for item in accepted
        ]
        diversity_report = check_diversity(rows, total_targets=run_total)

        report = gate.evaluate_pool([item.task for item in accepted])
        gate.assert_pool_valid(report)

        _require(
            all(
                item.opening_trace is not None
                and item.opening_trace.mode == "offline_test"
                for item in accepted
            ),
            "non-offline opening trace in dry-run",
        )
        _require(
            all(
                item.opening_trace is not None
                and item.opening_trace.source == "offline"
                for item in accepted
            ),
            "non-offline opening source in dry-run",
        )

        families: dict[str, dict[str, Any]] = {}
        for item in accepted:
            task_type, terminal = item.cell_key
            family_entry = families.setdefault(
                item.family_id,
                {
                    "task_type": task_type,
                    "terminal": terminal,
                    "difficulty_level": item.level,
                    "template_id": item.template.template_id,
                    "recipe_id": item.recipe_id,
                    "trigger_family": item.trigger_family,
                    "task_ids": [],
                    "permanently_excluded_from_holdout": True,
                    "exclusion_reason": (
                        "pilot family — used to set difficulty/calibration before the "
                        "T3 partition freeze; must never enter the final holdout "
                        "(Plan 030 family-unique holdout, DEFF ~ 1)"
                    ),
                },
            )
            family_entry["task_ids"].append(item.task.task_id)

        # ---- data outputs ----
        task_lines: list[str] = []
        membership_lines: list[str] = []
        for item in sorted(accepted, key=lambda x: (x.cell_key, x.level, x.task.task_id)):
            row = _task_row(item, run_id=run_id, recipes_evidence_id=recipes_evidence_id)
            task_bytes = canonical_json(row)
            task_lines.append(task_bytes.decode("utf-8"))
            membership_lines.append(
                canonical_json(_membership_row(item, run_id=run_id, task_bytes=task_bytes)).decode(
                    "utf-8"
                )
            )
        tasks_bytes = ("\n".join(task_lines) + "\n").encode("utf-8")
        membership_bytes = ("\n".join(membership_lines) + "\n").encode("utf-8")

        # ---- evidence outputs ----
        dryrun_report = _build_dryrun_report(attempt_rows, accepted)
        opening_rows = [
            _opening_trace_row(item.task.task_id, item.opening_trace)
            for item in accepted
            if item.opening_trace is not None
        ]
        _require(len(opening_rows) == len(accepted), "missing opening traces")
        opening_bytes = (
            "\n".join(canonical_json(row).decode("utf-8") for row in opening_rows)
            + ("\n" if opening_rows else "")
        ).encode("utf-8")
        families_payload = {
            "schema_version": SCHEMA_VERSION,
            "evidence_id": EVIDENCE_ID,
            "run_id": run_id,
            "permanently_excluded_from_holdout": True,
            "semantics": (
                "pilot families are calibration material for difficulty and the T3b "
                "partition freeze; every family here is permanently barred from the "
                "final holdout (family-unique holdout, DEFF ~ 1)"
            ),
            "families": {key: families[key] for key in sorted(families)},
        }
        recipes_bytes = canonical_json(_json_object(recipes_path))

        # ---- write staging ----
        data_files: dict[str, bytes] = {
            "tasks.jsonl": tasks_bytes,
            "membership.jsonl": membership_bytes,
        }
        evidence_files: dict[str, bytes] = {
            "dryrun_report.json": canonical_json(dryrun_report),
            "diversity_report.json": canonical_json(diversity_report),
            "pilot_families.json": canonical_json(families_payload),
            "zero_call_preflight.json": canonical_json(preflight),
            "provider_call_ledger.jsonl": b"",
            "opening_sources.jsonl": opening_bytes,
            "consumed_cell_recipes.json": recipes_bytes,
        }

        data_sha = {name: sha256_bytes(payload) for name, payload in data_files.items()}
        evidence_sha = {name: sha256_bytes(payload) for name, payload in evidence_files.items()}

        data_summary = _build_summary(
            run_id=run_id,
            scope="data",
            per_cell_per_level=per_cell_per_level,
            counts={
                "total_targets": run_total,
                "accepted": len(accepted),
                "cells": CELL_COUNT,
                "provider_calls": 0,
                "per_cell": TARGETS_PER_CELL,
                "per_cell_per_level": per_cell_per_level,
            },
            output_sha=data_sha,
            recipes_sha256=sha256_bytes(recipes_bytes),
            recipes_evidence_id=recipes_evidence_id,
        )
        evidence_summary = _build_summary(
            run_id=run_id,
            scope="evidence",
            per_cell_per_level=per_cell_per_level,
            counts={
                "total_targets": run_total,
                "accepted": len(accepted),
                "provider_calls": 0,
                "ledger_rows": 0,
                "opening_sources_all_offline": True,
            },
            output_sha=evidence_sha,
            recipes_sha256=sha256_bytes(recipes_bytes),
            recipes_evidence_id=recipes_evidence_id,
        )
        data_summary_bytes = _summary_with_self_hash(data_summary)
        evidence_summary_bytes = _summary_with_self_hash(evidence_summary)

        for name, payload in data_files.items():
            _atomic_write(staging_data / name, payload)
        _atomic_write(staging_data / "summary.json", data_summary_bytes)
        for name, payload in evidence_files.items():
            _atomic_write(staging_evidence / name, payload)
        _atomic_write(staging_evidence / "summary.json", evidence_summary_bytes)

        # ---- publish atomically ----
        refuse_existing_destinations(data_dir=data_dir, evidence_dir=evidence_dir)
        os.replace(staging_data, data_dir)
        staging_data = Path()
        os.replace(staging_evidence, evidence_dir)
        staging_evidence = Path()

        return {
            "status": "PASS_DRYRUN",
            "run_id": run_id,
            "provider_calls": 0,
            "accepted": len(accepted),
            "data_dir": _relative(data_dir),
            "evidence_dir": _relative(evidence_dir),
            "output_sha256": {
                **data_sha,
                **evidence_sha,
                "summary_data": file_sha256(data_dir / "summary.json"),
                "summary_evidence": file_sha256(evidence_dir / "summary.json"),
            },
        }
    finally:
        if old_cache_env is None:
            os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache_env
        shutil.rmtree(cache_dir, ignore_errors=True)
        for staging in (staging_data, staging_evidence):
            if not staging or not str(staging):
                continue
            try:
                resolved = staging.resolve()
            except FileNotFoundError:
                continue
            if resolved in {REPO_ROOT.resolve(), Path("/").resolve()}:
                continue
            if resolved.exists() and (
                resolved.is_relative_to(lane_parent.resolve())
                or resolved.is_relative_to(evidence_parent.resolve())
            ):
                shutil.rmtree(resolved)


def refuse_existing_destinations(*, data_dir: Path, evidence_dir: Path) -> None:
    if _dir_nonempty(data_dir):
        raise T3AGenerationError(f"refusing existing nonempty data destination: {data_dir}")
    if _dir_nonempty(evidence_dir):
        raise T3AGenerationError(f"refusing existing nonempty evidence destination: {evidence_dir}")


def _live_destination_check(*, data_dir: Path, evidence_dir: Path) -> None:
    """Live destinations: data dir must be empty; evidence dir must contain
    only the owner receipt, the archived bounded smoke (``smoke_2a/``), a
    preserved aborted run (``aborted_run_manifest.json`` +
    ``provider_call_ledger.jsonl`` + ``attempts/``) and per-run evidence
    under ``runs/`` — any other file → refuse (resume / overwrite forbidden,
    the receipt is never touched)."""

    if _dir_nonempty(data_dir):
        raise T3AGenerationError(f"refusing existing nonempty data destination: {data_dir}")
    if evidence_dir.is_dir():
        allowed = {
            "owner_provider_authorization_receipt.json",
            "smoke_2a",
            "runs",
            "aborted_run_manifest.json",
            "provider_call_ledger.jsonl",
            "attempts",
        }
        foreign = [
            path.name
            for path in evidence_dir.iterdir()
            if path.name not in allowed
        ]
        _require(
            not foreign,
            f"refusing live evidence destination with foreign files: {sorted(foreign)}",
        )


def _merge_into_evidence_dir(staging_evidence: Path, evidence_dir: Path) -> None:
    """Move a staged evidence tree into the live evidence dir (which already
    contains the owner receipt). Never touches the receipt; refuses any
    target-name collision with an existing file."""

    evidence_dir.mkdir(parents=True, exist_ok=True)
    for source in sorted(staging_evidence.rglob("*")):
        if source.is_dir():
            continue
        relative = source.relative_to(staging_evidence)
        target = evidence_dir / relative
        _require(
            not target.exists(),
            f"refusing to overwrite existing live evidence file: {relative}",
        )
        _atomic_write(target, source.read_bytes())


# ---------------------------------------------------------------------------
# Live generation driver (owner-receipt-gated; the only provider path)
# ---------------------------------------------------------------------------


def _target_specs_from_ladder(
    per_cell_per_level: int,
) -> list[tuple[str, str, DifficultyLevel, int]]:
    """Full-cell enumeration in the dry-run order (task_type × terminal × level × alloc).

    ``_level_allocation`` always emits four alloc slots (members 1/1/1/2 =
    5 targets per level); the number of TEMPLATES only decides which
    (template, persona) each slot uses, never how many slots exist.
    """

    specs: list[tuple[str, str, DifficultyLevel, int]] = []
    for task_type in TASK_TYPES:
        for terminal in TERMINAL_ACTIONS:
            for level in DIFFICULTY_LEVELS:
                alloc_count = len(_level_allocation(len(LADDER[(task_type, terminal)][level])))
                for alloc_index in range(per_cell_per_level):
                    if alloc_index >= alloc_count:
                        break
                    specs.append((task_type, terminal, level, alloc_index))
    return specs


def run_pilot_live(
    *,
    recipes_path: Path = DEFAULT_RECIPES_PATH,
    data_dir: Path = DEFAULT_LIVE_DATA_DIR,
    evidence_dir: Path = DEFAULT_LIVE_EVIDENCE_DIR,
    owner_receipt: Path,
    target_specs: Sequence[tuple[str, str, str, int]] | None = None,
    per_cell_per_level: int = TARGETS_PER_CELL_PER_LEVEL,
) -> dict[str, Any]:
    """Live pilot generation with real provider opening calls.

    Governance (owner receipt + staged spend discipline):
    - opening mode must be ``llm_required`` and the exact owner receipt must
      validate (sha + bindings); the receipt is never modified or rewritten;
    - every provider call goes through ``_attempt_journal``: per-target ceiling
      ``MAX_ATTEMPTS_PER_TARGET`` and absolute ceiling
      ``OPERATIONAL_PROVIDER_CEILING`` (540) are enforced fail-closed, each
      call is appended to ``provider_call_ledger.jsonl`` with the pinned
      model, token counts, raw-response sha256 and a secret_redaction marker;
    - ``target_specs`` (bounded smoke: e.g. 2 targets) or the full ladder;
    - a target that fails its ceiling fails the whole run fail-closed (no
      standard-lowering, no partial cell);
    - destinations must be empty (resume forbidden); publishing is atomic;
    - the run refuses before any call when preflight or receipts drift.
    """

    if resolve_opening_mode() != "llm_required":
        raise T3AGenerationError(
            "live generation requires AGENTIC_GOV_OPENING_MODE=llm_required "
            "(offline_test refuses the live path by design)"
        )
    _load_dotenv(REPO_ROOT / ".env")
    receipt = require_owner_receipt(owner_receipt)
    target_count = len(target_specs) if target_specs is not None else (
        CELL_COUNT * len(DIFFICULTY_LEVELS) * per_cell_per_level
    )
    _assert_receipt_bindings(
        receipt, target_count=target_count, per_cell_per_level=per_cell_per_level
    )
    preflight = _live_preflight(
        receipt_path=owner_receipt,
        data_dir=data_dir,
        evidence_dir=evidence_dir,
        target_count=target_count,
        per_cell_per_level=per_cell_per_level,
    )
    if preflight["status"] != "PASS":
        raise T3AGenerationError(f"live preflight failed: {preflight['checks']}")
    _require(
        _resolve_provider_model() == EXPECTED_PROVIDER_MODEL,
        f"OPENAI_MODEL must be {EXPECTED_PROVIDER_MODEL!r} (live run refuses otherwise)",
    )

    recipes = load_recipes(recipes_path)
    recipes_evidence_id = str(_json_object(recipes_path).get("evidence_id") or "")
    run_id = _live_run_id(target_count)

    lane_parent = data_dir.parent
    evidence_parent = evidence_dir.parent
    lane_parent.mkdir(parents=True, exist_ok=True)
    evidence_parent.mkdir(parents=True, exist_ok=True)
    staging_data = Path(tempfile.mkdtemp(prefix="p5t3a-live-data-", dir=str(lane_parent)))
    staging_evidence = Path(tempfile.mkdtemp(prefix="p5t3a-live-ev-", dir=str(evidence_parent)))
    cache_dir = Path(tempfile.mkdtemp(prefix="p5t3a-live-cache-"))
    old_cache_env = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(cache_dir)
    provider_counter: dict[str, int] = {"calls": 0, "per_target": 0}
    target_context: dict[str, Any] = {"request_id": "", "attempt_index": 0, "hand_build": False}
    # Each live run publishes under its own run-root so runs are independently
    # auditable (orchestrator requirement: aborted-run evidence stays intact;
    # every run gets a new run_id + new ledger).
    run_evidence_dir = evidence_dir / "runs" / run_id
    try:
        _require(
            staging_data.resolve().is_relative_to(lane_parent.resolve()),
            "staging data outside lane parent",
        )
        _require(
            staging_evidence.resolve().is_relative_to(evidence_parent.resolve()),
            "staging evidence outside evidence parent",
        )

        ledger_path = staging_evidence / "provider_call_ledger.jsonl"
        attempts_dir = staging_evidence / "attempts"
        accepted: list[AcceptedTask] = []
        attempt_rows: list[dict[str, Any]] = []

        specs = (
            [(task_type, terminal, level, alloc_index)
             for (task_type, terminal, level, alloc_index) in target_specs]
            if target_specs is not None
            else _target_specs_from_ladder(per_cell_per_level)
        )

        with _attempt_journal(
            call_ledger_path=ledger_path,
            attempts_dir=attempts_dir,
            run_id=run_id,
            target_context=target_context,
            provider_counter=provider_counter,
        ):
            # Dedup is per CELL (all levels share the cell's opening space —
            # mirrors the offline driver), not per spec.
            cell_used_openings: dict[tuple[str, str], set[str]] = {}
            for task_type, terminal, raw_level, alloc_index in specs:
                cell_key = (task_type, terminal)
                level = cast(DifficultyLevel, raw_level)
                templates = LADDER[cell_key][level]
                _require(
                    alloc_index < len(_level_allocation(len(templates))),
                    f"alloc_index {alloc_index} out of range for {cell_key} {level}",
                )
                template_index, persona_index, members = _level_allocation(
                    len(templates)
                )[alloc_index]
                template = templates[template_index]
                persona_pool = PERSONA_POOLS[template.persona_group]
                persona_key = f"{template.persona_group}:{persona_index % len(persona_pool)}"
                persona = dict(persona_pool[persona_index % len(persona_pool)])
                family_seed = _family_seed(cell_key, level, alloc_index)
                family_id = _family_id(
                    task_type, terminal, template, persona_key, family_seed
                )
                cell_openings = cell_used_openings.setdefault(cell_key, set())
                for member_index in range(members):
                    provider_counter["per_target"] = 0
                    accepted_one, attempts = _search_accept(
                        cell_key=cell_key,
                        level=level,
                        alloc_index=alloc_index,
                        template=template,
                        persona_key=persona_key,
                        persona=persona,
                        family_seed=family_seed,
                        family_id=family_id,
                        member_index=member_index,
                        recipes_by_type=recipes,
                        used_openings_in_cell=cell_openings,
                        live=True,
                        target_context=target_context,
                    )
                    if accepted_one is not None:
                        # Per-target provider spend (journal counts network
                        # calls; reset before this target's search began).
                        accepted_one.provider_calls = int(provider_counter["per_target"])
                    for attempt in attempts:
                        attempt_rows.append(
                            {
                                "cell": f"{task_type}×{terminal}",
                                "difficulty_level": level,
                                "candidate_task_id": attempt.candidate_task_id,
                                "outcome": attempt.outcome,
                                "reason": attempt.reason,
                            }
                        )
                    if accepted_one is None:
                        raise T3AGenerationError(
                            f"live target failed after {MAX_ATTEMPTS_PER_TARGET} provider attempts "
                            f"(fail-closed, no standard lowering): cell={cell_key} level={level} "
                            f"alloc={alloc_index} member={member_index}"
                        )
                    accepted.append(accepted_one)

        expected_targets = sum(
            _level_allocation(len(LADDER[(task_type, terminal)][cast(DifficultyLevel, level)]))[alloc_index][2]
            for (task_type, terminal, level, alloc_index) in specs
        )
        _require(
            len(accepted) == expected_targets,
            f"live accepted {len(accepted)} != expected targets {expected_targets}",
        )
        _require(
            provider_counter["calls"] <= OPERATIONAL_PROVIDER_CEILING,
            f"provider calls {provider_counter['calls']} exceed ceiling {OPERATIONAL_PROVIDER_CEILING}",
        )

        rows = [
            DiversityRow(
                task_id=item.task.task_id,
                cell_key=item.cell_key,
                difficulty_level=item.level,
                family_id=item.family_id,
                template_key=_template_key(item.task, item.template),
                opening_message=item.task.opening_message,
            )
            for item in accepted
        ]
        # The pinned 25% template share is only meaningful for the full 180
        # pool; bounded smoke pools pass a relaxed threshold while the other
        # two rules (family floor scaled to cell size, no identical opening
        # within a cell) stay hard at every pool size.
        full_run = len(accepted) == TOTAL_TARGETS
        diversity_report = check_diversity(
            rows,
            total_targets=len(accepted),
            template_share_threshold=MAX_TEMPLATE_SHARE if full_run else 1.0,
        )

        report = gate.evaluate_pool([item.task for item in accepted])
        gate.assert_pool_valid(report)

        _require(
            all(
                item.opening_trace is not None
                and item.opening_trace.mode == "llm_required"
                and item.opening_trace.source == "llm"
                and not item.opening_trace.cache_hit
                for item in accepted
            ),
            "non-live opening trace in live run",
        )

        families: dict[str, dict[str, Any]] = {}
        for item in accepted:
            task_type, terminal = item.cell_key
            family_entry = families.setdefault(
                item.family_id,
                {
                    "task_type": task_type,
                    "terminal": terminal,
                    "difficulty_level": item.level,
                    "template_id": item.template.template_id,
                    "recipe_id": item.recipe_id,
                    "trigger_family": item.trigger_family,
                    "task_ids": [],
                    "permanently_excluded_from_holdout": True,
                    "exclusion_reason": (
                        "pilot family — real provider openings used for difficulty "
                        "calibration; must never enter the final holdout "
                        "(Plan 030 family-unique holdout, DEFF ~ 1)"
                    ),
                },
            )
            family_entry["task_ids"].append(item.task.task_id)

        # ---- data outputs ----
        task_lines: list[str] = []
        membership_lines: list[str] = []
        for item in sorted(accepted, key=lambda x: (x.cell_key, x.level, x.task.task_id)):
            row = _task_row(
                item, run_id=run_id, recipes_evidence_id=recipes_evidence_id, live=True
            )
            task_bytes = canonical_json(row)
            task_lines.append(task_bytes.decode("utf-8"))
            membership_lines.append(
                canonical_json(
                    _membership_row(item, run_id=run_id, task_bytes=task_bytes, live=True)
                ).decode("utf-8")
            )
        tasks_bytes = ("\n".join(task_lines) + "\n").encode("utf-8")
        membership_bytes = ("\n".join(membership_lines) + "\n").encode("utf-8")

        # ---- evidence outputs ----
        live_report = _build_live_report(
            attempt_rows=attempt_rows,
            accepted=accepted,
            run_id=run_id,
            provider_counter=provider_counter,
            ledger_path=ledger_path,
        )
        opening_rows = [
            _opening_trace_row(item.task.task_id, item.opening_trace)
            for item in accepted
            if item.opening_trace is not None
        ]
        _require(len(opening_rows) == len(accepted), "missing opening traces")
        opening_bytes = (
            "\n".join(canonical_json(row).decode("utf-8") for row in opening_rows)
            + ("\n" if opening_rows else "")
        ).encode("utf-8")
        families_payload = {
            "schema_version": SCHEMA_VERSION,
            "evidence_id": LIVE_EVIDENCE_ID,
            "run_id": run_id,
            "permanently_excluded_from_holdout": True,
            "semantics": (
                "live pilot families are calibration material for difficulty and the "
                "T3 partition freeze; every family here is permanently barred from "
                "the final holdout (family-unique holdout, DEFF ~ 1); may_enter_gradient "
                "= true (train/dev admissible), never holdout"
            ),
            "families": {key: families[key] for key in sorted(families)},
        }
        recipes_bytes = canonical_json(_json_object(recipes_path))
        ledger_bytes = ledger_path.read_bytes() if ledger_path.is_file() else b""

        evidence_files: dict[str, bytes] = {
            "live_report.json": canonical_json(live_report),
            "diversity_report.json": canonical_json(diversity_report),
            "pilot_families.json": canonical_json(families_payload),
            "live_preflight.json": canonical_json(preflight),
            "provider_call_ledger.jsonl": ledger_bytes,
            "opening_sources.jsonl": opening_bytes,
            "consumed_cell_recipes.json": recipes_bytes,
        }
        data_files: dict[str, bytes] = {
            "tasks.jsonl": tasks_bytes,
            "membership.jsonl": membership_bytes,
        }

        data_sha = {name: sha256_bytes(payload) for name, payload in data_files.items()}
        evidence_sha = {name: sha256_bytes(payload) for name, payload in evidence_files.items()}

        ledger_rows = ledger_bytes.count(b"\n") if ledger_bytes else 0
        discarded = sum(
            1
            for line in ledger_bytes.splitlines()
            if json.loads(line).get("discarded_hand_build_opening") is True
        )
        data_summary = _build_summary(
            run_id=run_id,
            scope="data",
            per_cell_per_level=per_cell_per_level,
            counts={
                "total_targets": len(accepted),
                "accepted": len(accepted),
                "provider_calls": provider_counter["calls"],
                "ledger_rows": ledger_rows,
                "discarded_hand_build_calls": discarded,
            },
            output_sha=data_sha,
            recipes_sha256=sha256_bytes(recipes_bytes),
            recipes_evidence_id=recipes_evidence_id,
            live=True,
        )
        evidence_summary = _build_summary(
            run_id=run_id,
            scope="evidence",
            per_cell_per_level=per_cell_per_level,
            counts={
                "total_targets": len(accepted),
                "accepted": len(accepted),
                "provider_calls": provider_counter["calls"],
                "ledger_rows": ledger_rows,
                "opening_sources_all_llm": True,
                "discarded_hand_build_calls": discarded,
            },
            output_sha=evidence_sha,
            recipes_sha256=sha256_bytes(recipes_bytes),
            recipes_evidence_id=recipes_evidence_id,
            live=True,
        )
        data_summary_bytes = _summary_with_self_hash(data_summary)
        evidence_summary_bytes = _summary_with_self_hash(evidence_summary)

        for name, payload in data_files.items():
            _atomic_write(staging_data / name, payload)
        _atomic_write(staging_data / "summary.json", data_summary_bytes)
        for name, payload in evidence_files.items():
            _atomic_write(staging_evidence / name, payload)
        for attempt_file in sorted(attempts_dir.rglob("*.json")):
            _atomic_write(staging_evidence / "attempts" / attempt_file.relative_to(attempts_dir), attempt_file.read_bytes())
        _atomic_write(staging_evidence / "summary.json", evidence_summary_bytes)

        # ---- publish (data atomic; evidence merged under runs/<run_id>) ----
        _live_destination_check(data_dir=data_dir, evidence_dir=evidence_dir)
        os.replace(staging_data, data_dir)
        staging_data = Path()
        _merge_into_evidence_dir(staging_evidence, run_evidence_dir)
        staging_evidence = Path()

        return {
            "status": "PASS_LIVE",
            "run_id": run_id,
            "provider_calls": provider_counter["calls"],
            "provider_ceiling": OPERATIONAL_PROVIDER_CEILING,
            "accepted": len(accepted),
            "discarded_hand_build_calls": discarded,
            "data_dir": _relative(data_dir),
            "evidence_dir": _relative(run_evidence_dir),
            "output_sha256": {
                **data_sha,
                **evidence_sha,
                "summary_data": file_sha256(data_dir / "summary.json"),
                "summary_evidence": file_sha256(run_evidence_dir / "summary.json"),
            },
        }
    finally:
        if old_cache_env is None:
            os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache_env
        shutil.rmtree(cache_dir, ignore_errors=True)
        # Ceiling-abort preservation (brief §7.1): if provider calls happened
        # and the run failed before publishing, keep the accumulated ledger +
        # per-attempt files as evidence beside the owner receipt so the spend
        # record survives. Best-effort; never touches a published destination.
        if (
            staging_evidence
            and str(staging_evidence)
            and staging_evidence.exists()
            and provider_counter["calls"] > 0
            and not data_dir.exists()
            and evidence_dir != staging_evidence
        ):
            try:
                ledger_path = staging_evidence / "provider_call_ledger.jsonl"
                if ledger_path.is_file():
                    manifest = {
                        "schema_version": SCHEMA_VERSION,
                        "evidence_id": LIVE_EVIDENCE_ID,
                        "check_type": "ABORTED_RUN_MANIFEST",
                        "run_id": run_id,
                        "status": "ABORTED",
                        "provider_calls": int(provider_counter["calls"]),
                        "ledger_rows": ledger_path.read_bytes().count(b"\n"),
                        "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
                    }
                    _atomic_json(staging_evidence / "aborted_run_manifest.json", manifest)
                _merge_into_evidence_dir(staging_evidence, run_evidence_dir)
            except Exception:
                # Preservation is best-effort; the run error itself is primary.
                pass
        for staging in (staging_data, staging_evidence):
            if not staging or not str(staging):
                continue
            try:
                resolved = staging.resolve()
            except FileNotFoundError:
                continue
            if resolved in {REPO_ROOT.resolve(), Path("/").resolve()}:
                continue
            if resolved.exists() and (
                resolved.is_relative_to(lane_parent.resolve())
                or resolved.is_relative_to(evidence_parent.resolve())
            ):
                shutil.rmtree(resolved)
        if old_cache_env is None:
            os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache_env
        shutil.rmtree(cache_dir, ignore_errors=True)
        for staging in (staging_data, staging_evidence):
            if not staging or not str(staging):
                continue
            try:
                resolved = staging.resolve()
            except FileNotFoundError:
                continue
            if resolved in {REPO_ROOT.resolve(), Path("/").resolve()}:
                continue
            if resolved.exists() and (
                resolved.is_relative_to(lane_parent.resolve())
                or resolved.is_relative_to(evidence_parent.resolve())
            ):
                shutil.rmtree(resolved)


def _build_live_report(
    *,
    attempt_rows: Sequence[Mapping[str, Any]],
    accepted: Sequence[AcceptedTask],
    run_id: str,
    provider_counter: Mapping[str, int],
    ledger_path: Path,
) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    for attempt in attempt_rows:
        cell = str(attempt["cell"])
        level = str(attempt["difficulty_level"])
        entry = cells.setdefault(
            cell,
            {level_key: {"targets": 0, "accepted": 0, "attempted_candidates": 0, "rejected_candidates": 0, "failure_reasons": {}} for level_key in DIFFICULTY_LEVELS},
        )
        level_entry = entry[level]
        level_entry["attempted_candidates"] += 1
        if attempt["outcome"] == "valid":
            level_entry["accepted"] += 1
        else:
            level_entry["rejected_candidates"] += 1
            reason = str(attempt["reason"] or "unknown")
            category = reason.split(":", 1)[0]
            level_entry["failure_reasons"][category] = (
                level_entry["failure_reasons"].get(category, 0) + 1
            )
    for item in accepted:
        task_type, terminal = item.cell_key
        cell = f"{task_type}×{terminal}"
        cells[cell][item.level]["targets"] += 1

    ledger_rows: list[dict[str, Any]] = []
    if ledger_path.is_file():
        for line in ledger_path.read_bytes().splitlines():
            if not line.strip():
                continue
            ledger_rows.append(json.loads(line))
    outcome_counts: dict[str, int] = {}
    discarded = 0
    total_tokens = 0
    for row in ledger_rows:
        outcome_counts[str(row.get("outcome"))] = outcome_counts.get(str(row.get("outcome")), 0) + 1
        if row.get("discarded_hand_build_opening") is True:
            discarded += 1
        total_tokens += int(row.get("total_tokens") or 0)

    per_target = [
        {
            "task_id": item.task.task_id,
            "cell": f"{item.cell_key[0]}×{item.cell_key[1]}",
            "difficulty_level": item.level,
            "offline_construction_tries": item.construction_tries,
            "provider_calls": item.provider_calls,
        }
        for item in accepted
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": LIVE_EVIDENCE_ID,
        "check_type": "LIVE_REPORT",
        "run_id": run_id,
        "provider_calls": int(provider_counter["calls"]),
        "provider_ceiling": OPERATIONAL_PROVIDER_CEILING,
        "ledger_rows": len(ledger_rows),
        "outcome_counts": outcome_counts,
        "discarded_hand_build_calls": discarded,
        "total_tokens": total_tokens,
        "offline_construction_tries_total": sum(
            item.construction_tries for item in accepted
        ),
        "per_target": per_target,
        "cells": {key: cells[key] for key in sorted(cells)},
        "totals": {
            "targets": len(accepted),
            "accepted": len(accepted),
            "attempted_candidates": len(attempt_rows),
            "rejected_candidates": len(attempt_rows) - len(accepted),
        },
    }


def _build_dryrun_report(
    attempt_rows: Sequence[Mapping[str, Any]],
    accepted: Sequence[AcceptedTask],
) -> dict[str, Any]:
    cells: dict[str, dict[str, Any]] = {}
    for attempt in attempt_rows:
        cell = str(attempt["cell"])
        level = str(attempt["difficulty_level"])
        entry = cells.setdefault(
            cell,
            {level_key: {"targets": 0, "accepted": 0, "attempted_candidates": 0, "rejected_candidates": 0, "failure_reasons": {}} for level_key in DIFFICULTY_LEVELS},
        )
        level_entry = entry[level]
        level_entry["attempted_candidates"] += 1
        if attempt["outcome"] == "valid":
            level_entry["accepted"] += 1
        else:
            level_entry["rejected_candidates"] += 1
            reason = str(attempt["reason"] or "unknown")
            category = reason.split(":", 1)[0]
            level_entry["failure_reasons"][category] = (
                level_entry["failure_reasons"].get(category, 0) + 1
            )
    for item in accepted:
        task_type, terminal = item.cell_key
        cell = f"{task_type}×{terminal}"
        cells[cell][item.level]["targets"] += 1
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "check_type": "DRYRUN_REPORT",
        "provider_calls": 0,
        "training_supply_prior": dict(TRAINING_SUPPLY),
        "training_supply_source": (
            "plan030_sft_coverage_audit_evidence (addendum A, 2026-08-07): "
            "base SFT + P4 booster rows per cell; difficulty/trigger prior only, "
            "never a validity criterion"
        ),
        "cells": {key: cells[key] for key in sorted(cells)},
        "totals": {
            "targets": len(accepted),
            "accepted": len(accepted),
            "attempted_candidates": len(attempt_rows),
            "rejected_candidates": len(attempt_rows) - len(accepted),
        },
    }


def _build_summary(
    *,
    run_id: str,
    scope: str,
    per_cell_per_level: int,
    counts: dict[str, Any],
    output_sha: dict[str, str],
    recipes_sha256: str,
    recipes_evidence_id: str,
    live: bool = False,
) -> dict[str, Any]:
    if live:
        warning = (
            "本目录是真实 provider pilot 产物：may_enter_gradient=true（可进 train/dev），"
            "但 pilot families 永久排除于 final holdout（family-unique holdout, DEFF ~ 1）。"
            "provider 调用逐条记录于 provider_call_ledger.jsonl；产物不可字节重放（LLM 非确定性），"
            "权威性由 ledger + 有效性收尾门 + 多样性 gate 保证。"
        )
        evidence_id = LIVE_EVIDENCE_ID
    else:
        warning = (
            "本目录是 offline dry-run 产物（non-scientific）：不可进入任何梯度或评测路径；"
            "pilot families 永久排除于 final holdout（family-unique holdout, DEFF ~ 1）。"
        )
        evidence_id = EVIDENCE_ID
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": evidence_id,
        "run_id": run_id,
        "scope": scope,
        "warning": warning,
        "config": {
            "per_cell_per_level": per_cell_per_level,
            "targets_per_cell": TARGETS_PER_CELL,
            "cells": CELL_COUNT,
            "min_distinct_families_per_cell": MIN_DISTINCT_FAMILIES_PER_CELL,
            "max_template_share": MAX_TEMPLATE_SHARE,
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "operational_provider_ceiling": OPERATIONAL_PROVIDER_CEILING,
        },
        "counts": counts,
        "recipes_sha256": recipes_sha256,
        "recipes_evidence_id": recipes_evidence_id,
        "output_sha256": {name: output_sha[name] for name in sorted(output_sha)},
        "self_sha256": "",
    }


def _summary_with_self_hash(summary: dict[str, Any]) -> bytes:
    payload = dict(summary)
    payload["self_sha256"] = sha256_bytes(canonical_json(payload))
    return canonical_json(payload)


# ---------------------------------------------------------------------------
# verify (byte-recompute, pure function, no live values)
# ---------------------------------------------------------------------------


def verify_dryrun(
    *,
    recipes_path: Path = DEFAULT_RECIPES_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Re-run the whole generation in memory and require byte identity.

    Fails closed on any diff (including a flipped byte in a task). The
    persisted summary's recorded ``recipes_sha256`` must match the input file,
    so verify cannot silently run against a different recipes source than the
    one the dry-run consumed.
    """

    data_summary = _json_object(data_dir / "summary.json")
    _require(
        data_summary.get("recipes_sha256")
        == sha256_bytes(canonical_json(_json_object(recipes_path))),
        "recipes file differs from the one consumed by the dry-run (sha mismatch)",
    )
    per_cell_per_level = int(data_summary["config"]["per_cell_per_level"])

    with tempfile.TemporaryDirectory(prefix="p5t3a-verify-") as tmp:
        tmp_path = Path(tmp)
        rebuilt_data = tmp_path / "data"
        rebuilt_evidence = tmp_path / "evidence"
        rebuild = run_pilot_dryrun(
            recipes_path=recipes_path,
            data_dir=rebuilt_data,
            evidence_dir=rebuilt_evidence,
            per_cell_per_level=per_cell_per_level,
        )
        _require(rebuild["provider_calls"] == 0, "rebuild made provider calls")
        _require(rebuild["accepted"] == data_summary["counts"]["accepted"], "accepted count drift")

        diffs: list[str] = []
        for expected_dir, rebuilt_dir in (
            (data_dir, rebuilt_data),
            (evidence_dir, rebuilt_evidence),
        ):
            expected_files = sorted(path.name for path in expected_dir.iterdir())
            rebuilt_files = sorted(path.name for path in rebuilt_dir.iterdir())
            if expected_files != rebuilt_files:
                diffs.append(
                    f"file set differs in {expected_dir.name}: "
                    f"{expected_files} vs {rebuilt_files}"
                )
                continue
            for name in expected_files:
                expected = (expected_dir / name).read_bytes()
                actual = (rebuilt_dir / name).read_bytes()
                if expected != actual:
                    diffs.append(f"byte mismatch in {expected_dir.name}/{name}")
        if diffs:
            raise T3AGenerationError("verify failed: " + "; ".join(diffs))

        ledger = (evidence_dir / "provider_call_ledger.jsonl").read_bytes()
        _require(ledger == b"", "provider_call_ledger must be empty (zero provider calls)")

    return {
        "status": "PASS_VERIFY",
        "run_id": data_summary.get("run_id"),
        "provider_calls": 0,
        "files_byte_identical": True,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan 030 P5-T3A pilot generator (offline dry-run + governance skeleton)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    dry = sub.add_parser("dry-run", help="Offline pilot generation (zero provider calls)")
    dry.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES_PATH)
    dry.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    dry.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    dry.add_argument("--owner-receipt", type=Path, default=None)
    dry.add_argument(
        "--per-cell-per-level",
        type=int,
        default=TARGETS_PER_CELL_PER_LEVEL,
        help="targets per (cell, level); default 5 (locked)",
    )

    pre = sub.add_parser("preflight", help="Zero-call static preflight")
    pre.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES_PATH)
    pre.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    pre.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    pre.add_argument("--per-cell-per-level", type=int, default=TARGETS_PER_CELL_PER_LEVEL)

    ver = sub.add_parser("verify", help="Byte-recompute verify of a dry-run")
    ver.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES_PATH)
    ver.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ver.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    run = sub.add_parser(
        "run", help="Live generation — owner-receipt-gated, real provider opening calls"
    )
    run.add_argument("--owner-receipt", type=Path, required=True)
    run.add_argument("--recipes", type=Path, default=DEFAULT_RECIPES_PATH)
    run.add_argument("--data-dir", type=Path, default=DEFAULT_LIVE_DATA_DIR)
    run.add_argument("--evidence-dir", type=Path, default=DEFAULT_LIVE_EVIDENCE_DIR)
    run.add_argument(
        "--per-cell-per-level",
        type=int,
        default=TARGETS_PER_CELL_PER_LEVEL,
        help="targets per (cell, level); default 5 (locked)",
    )
    run.add_argument(
        "--targets",
        type=str,
        default=None,
        help="bounded smoke: comma-separated (task_type,terminal,level,alloc) specs, "
        "e.g. 'account_balance_query,Finish,L1,0,account_balance_query,FinishWithRefusal,L1,0' "
        "(default: full ladder)",
    )

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "preflight":
        result = zero_call_preflight(
            recipes_path=args.recipes,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            per_cell_per_level=args.per_cell_per_level,
        )
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if result["status"] == "PASS" else 1
    if args.command == "dry-run":
        result = run_pilot_dryrun(
            recipes_path=args.recipes,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            per_cell_per_level=args.per_cell_per_level,
            owner_receipt=args.owner_receipt,
        )
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.command == "verify":
        result = verify_dryrun(
            recipes_path=args.recipes,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
        )
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.command == "run":
        target_specs: list[tuple[str, str, str, int]] | None = None
        if args.targets:
            parts = [part.strip() for part in args.targets.split(",") if part.strip()]
            _require(
                len(parts) % 4 == 0 and bool(parts),
                "--targets must be (task_type,terminal,level,alloc) tuples",
            )
            target_specs = [
                (parts[i], parts[i + 1], parts[i + 2], int(parts[i + 3]))
                for i in range(0, len(parts), 4)
            ]
            _require(
                all(spec[2] in DIFFICULTY_LEVELS for spec in target_specs),
                "--targets level must be L1/L2/L3",
            )
        result = run_pilot_live(
            recipes_path=args.recipes,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            owner_receipt=args.owner_receipt,
            target_specs=target_specs,
            per_cell_per_level=args.per_cell_per_level,
        )
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    raise T3AGenerationError(f"unknown command: {args.command}")


__all__ = [
    "DIFFICULTY_LEVELS",
    "LADDER",
    "LIVE_EVIDENCE_ID",
    "MAX_ATTEMPTS_PER_TARGET",
    "MAX_CONSTRUCTION_TRIES",
    "MAX_TEMPLATE_SHARE",
    "MIN_DISTINCT_FAMILIES_PER_CELL",
    "OPERATIONAL_PROVIDER_CEILING",
    "SEED",
    "TARGETS_PER_CELL",
    "TARGETS_PER_CELL_PER_LEVEL",
    "TOTAL_TARGETS",
    "T3AGenerationError",
    "build_fixture_recipes",
    "check_diversity",
    "guard_opening_mode",
    "load_recipes",
    "require_owner_receipt",
    "run_pilot_dryrun",
    "run_pilot_live",
    "verify_dryrun",
    "zero_call_preflight",
]


if __name__ == "__main__":
    raise SystemExit(cli())
