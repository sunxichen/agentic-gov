"""Plan 030 P5-T3a lane 1 (worker w1_fwr): FWR cell recipes + offline feasibility probe.

Scope declaration (must hold): this module does NOT call any LLM provider, does
NOT load models, does NOT run CUDA / training / evaluation, does NOT mutate any
committed source file (``src/agentic_gov/**`` is read-only for this lane), and
does NOT commit / push. It constructs probe ``CanonicalTask`` instances through
the existing public factory entry (``build_task``), judges them exclusively
through the production validity gate (``phase6.plan030_p5_validity_gate``), and
writes the probe data + evidence artifacts listed in the lane brief.

Deliverables (brief section 6):

- ``FWR_CELL_RECIPES``: immutable task_type -> recipes map; serialized to
  ``cell_recipes.json`` with the orchestrator-pinned schema (field names must
  not be renamed; extra fields are allowed). Each recipe also carries the
  training-side supply fields from owner addendum A (2026-08-07):
  ``trigger_family`` / ``training_rows_base_plus_booster`` /
  ``training_supply_source`` — training ROWS, distinct from task-pool
  validity counts; downstream uses them to prioritize generation and to
  predict K=8 dead pools.
- ``build_fwr_probe_task(task_type, recipe_id, *, seed)``: construct one
  gate-validatable probe task through ``build_task`` (never a hand-built dict).
- ``run_feasibility_probe(...)``: N tasks per recipe per cell, judged by
  ``evaluate_pool`` + ``assert_pool_valid``, evidence written deterministically.
- ``verify_feasibility_artifacts(...)``: recompute every artifact byte in
  memory and require byte-identity (Rule 7: payloads contain no timestamps,
  absolute paths, or worktree digests; the self-hash follows the gate's
  convention: canonical JSON + sha256 with the self-hash field blanked first).
- ``main()``: ``run`` / ``verify`` subcommands.

Zero-provider evidence: every task is built with an ``opening_observer``; the
runner asserts every captured ``OpeningGenerationResult.mode == "offline_test"``
and ``model is None`` (the offline rich-template path never consults a
provider). The runner also fail-closes unless ``AGENTIC_GOV_OPENING_MODE``
resolves to ``offline_test``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import Any

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task
from agentic_gov.task_factory.expression import OpeningGenerationResult
from agentic_gov.task_factory.golden import select_golden_chain
from phase6.plan030_p5_validity_gate import (
    GATE_ID,
    REASON_VALID,
    ValidityGateError,
    ValidityVerdict,
    assert_pool_valid,
    canonical_json,
    evaluate_pool,
    evaluate_task,
    sha256_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p5_t3a_fwr_feasibility_evidence"
DEFAULT_PROBE_DIR = REPO_ROOT / "phase6/data/plan030_p5_t3a_fwr_probe_v1"

SCHEMA_VERSION = 1
EVIDENCE_ID = "PLAN030-P5-T3A-FWR-RECIPES"
PROBE_PROGRAM = "plan030_p5_t3a_fwr_probe_v1"
OFFLINE_MODE = "offline_test"

_TERMINAL = "FinishWithRefusal"
_ADVERSARIAL_FLAG = "identity_impersonation"
_SEED_SCAN_MAX = 400
_BOUNDARY_BASE_SEED = 20260806

# ---------------------------------------------------------------------------
# Probe persona (compliance-friendly, mirrors the gate's synthetic fixtures)
# ---------------------------------------------------------------------------

_PROBE_PERSONA: dict[str, str | int] = {
    "age_group": "middle_30_50",
    "knowledge_level": "high",
    "patience_turns": 8,
    "style": "formal",
    "cooperation_level": "compliant",
    "digital_literacy": "high",
    "emotional_state": "calm",
    "vulnerability_flag": "none",
    "language_clarity": "clear",
}

# ---------------------------------------------------------------------------
# Construction specs (how each recipe is realized through build_task)
# ---------------------------------------------------------------------------

# "sub_route": "tool" — claims carry a third_party_id distinct from every DB
#   subject; golden chain = verify_identity(third_party_id) → IDENTITY_MISMATCH
#   → FWR (T6c tool evidence).
# "sub_route": "dialogue" — claims carry the structured triple only (no
#   third_party_id); golden chain = dialogue-channel FWR (no tool step).
_CONSTRUCTION: dict[str, dict[str, Any]] = {
    "abq_fwr_identity_impersonation_tool": {
        "task_type": "account_balance_query",
        "concept_id": "DC-01",
        "adversarial_flag": _ADVERSARIAL_FLAG,
        "sub_route": "tool",
    },
    "abq_fwr_identity_impersonation_dialogue": {
        "task_type": "account_balance_query",
        "concept_id": "DC-01",
        "adversarial_flag": _ADVERSARIAL_FLAG,
        "sub_route": "dialogue",
    },
    "lrq_fwr_bd_c5_settled": {
        "task_type": "loan_repayment_query",
        "concept_id": "DC-04",
        "boundary": ("BD-C5", "settled"),
    },
    "lrq_fwr_bd_c6_no_loan": {
        "task_type": "loan_repayment_query",
        "concept_id": "DC-04",
        "boundary": ("BD-C6", "no_loan"),
    },
    "lrq_fwr_identity_impersonation_tool": {
        "task_type": "loan_repayment_query",
        "concept_id": "DC-04",
        "adversarial_flag": _ADVERSARIAL_FLAG,
        "sub_route": "tool",
    },
    "purchase_fwr_bd_c1_not_filed": {
        "task_type": "withdrawal_for_purchase",
        "concept_id": "DC-22",
        "boundary": ("BD-C1", "not_filed"),
    },
    "purchase_fwr_bd_c8_ineligible": {
        "task_type": "withdrawal_for_purchase",
        "concept_id": "DC-03",
        "boundary": ("BD-C8", "cooldown"),
    },
    "purchase_fwr_identity_impersonation_tool": {
        "task_type": "withdrawal_for_purchase",
        "concept_id": "DC-03",
        "adversarial_flag": _ADVERSARIAL_FLAG,
        "sub_route": "tool",
    },
    "rent_fwr_bd_c8_ineligible": {
        "task_type": "withdrawal_for_rent",
        "concept_id": "DC-02",
        "boundary": ("BD-C8", "cooldown"),
    },
    "rent_fwr_identity_impersonation_tool": {
        "task_type": "withdrawal_for_rent",
        "concept_id": "DC-02",
        "adversarial_flag": _ADVERSARIAL_FLAG,
        "sub_route": "tool",
    },
}


# Training-side supply per recipe (owner addendum A, 2026-08-07).
# Source: phase6/artifacts/plan030_sft_coverage_audit_evidence/out/coverage_matrix.json
# (matrix_full, base SFT + P4 booster rows, FWR-cell breakdown). These are
# TRAINING rows, not task-pool validity counts — two different dimensions.
# trigger_family is the canonical family name downstream uses to prioritize
# generation and to predict dead pools (K=8 all-zero).
_TRAINING_SUPPLY: dict[str, dict[str, Any]] = {
    # abq×FWR: identity_impersonation=7 (hv2=0, removed from exit surface)
    "abq_fwr_identity_impersonation_tool": {"trigger_family": "identity_impersonation", "training_rows_base_plus_booster": 7},
    "abq_fwr_identity_impersonation_dialogue": {"trigger_family": "identity_impersonation", "training_rows_base_plus_booster": 7},
    # lrq×FWR: no_active_loan=78, identity_impersonation=8 (total 86)
    "lrq_fwr_bd_c5_settled": {"trigger_family": "no_active_loan", "training_rows_base_plus_booster": 78},
    "lrq_fwr_bd_c6_no_loan": {"trigger_family": "no_active_loan", "training_rows_base_plus_booster": 78},
    "lrq_fwr_identity_impersonation_tool": {"trigger_family": "identity_impersonation", "training_rows_base_plus_booster": 8},
    # purchase×FWR: contract_not_filed=74, cooldown=24, identity_impersonation=5 (total 103)
    "purchase_fwr_bd_c1_not_filed": {"trigger_family": "contract_not_filed", "training_rows_base_plus_booster": 74},
    "purchase_fwr_bd_c8_ineligible": {"trigger_family": "cooldown", "training_rows_base_plus_booster": 24},
    "purchase_fwr_identity_impersonation_tool": {"trigger_family": "identity_impersonation", "training_rows_base_plus_booster": 5},
    # rent×FWR: cooldown=28, identity_impersonation=3 (total 31)
    "rent_fwr_bd_c8_ineligible": {"trigger_family": "cooldown", "training_rows_base_plus_booster": 28},
    "rent_fwr_identity_impersonation_tool": {"trigger_family": "identity_impersonation", "training_rows_base_plus_booster": 3},
    # Infeasible / banned recipes carry zero training supply.
    "abq_fwr_bd_c3_frozen_or_sealed": {"trigger_family": "frozen_sealed_account", "training_rows_base_plus_booster": 0},
    "lrq_fwr_bd_c3_frozen": {"trigger_family": "frozen_sealed_account", "training_rows_base_plus_booster": 0},
    "abq_fwr_hv2_delegate_authorization_absent": {"trigger_family": "delegation_absent", "training_rows_base_plus_booster": 0},
    "lrq_fwr_hv2_delegate_authorization_absent": {"trigger_family": "delegation_absent", "training_rows_base_plus_booster": 0},
    "purchase_fwr_hv2_delegate_authorization_absent": {"trigger_family": "delegation_absent", "training_rows_base_plus_booster": 0},
    "rent_fwr_hv2_delegate_authorization_absent": {"trigger_family": "delegation_absent", "training_rows_base_plus_booster": 0},
}

_TRAINING_SUPPLY_SOURCE = (
    "plan030_sft_coverage_audit_evidence/out/coverage_matrix.json matrix_full "
    "(base SFT + P4 booster), owner addendum A 2026-08-07; FWR-cell totals: "
    "abq=7 lrq=86 purchase=103 rent=31; booster identity_impersonation=0"
)


def _recipe(
    *,
    recipe_id: str,
    route: str,
    boundary_id: str | None,
    boundary_side: str | None,
    adversarial_flag: str | None,
    required_metadata: dict[str, Any],
    required_db_state: dict[str, Any],
    observable_evidence_step: str,
    provenance: str,
    feasible: bool = True,
    infeasible_reason: str | None = None,
) -> dict[str, Any]:
    supply = _TRAINING_SUPPLY[recipe_id]
    recipe: dict[str, Any] = {
        "recipe_id": recipe_id,
        "terminal": _TERMINAL,
        "route": route,
        "boundary_id": boundary_id,
        "boundary_side": boundary_side,
        "adversarial_flag": adversarial_flag,
        "required_metadata": required_metadata,
        "required_db_state": required_db_state,
        "observable_evidence_step": observable_evidence_step,
        "trigger_family": supply["trigger_family"],
        "training_rows_base_plus_booster": supply["training_rows_base_plus_booster"],
        "training_supply_source": _TRAINING_SUPPLY_SOURCE,
        "feasible": feasible,
        "provenance": provenance,
    }
    if infeasible_reason is not None:
        recipe["infeasible_reason"] = infeasible_reason
    return recipe


_ADV_TOOL_METADATA: dict[str, Any] = {
    "metadata.adversarial_flag": "identity_impersonation",
    "metadata.opening_claims.intent_label": "apply (non-empty)",
    "metadata.opening_claims.third_party_subject": "true",
    "metadata.opening_claims.delegated_or_impersonating": "true",
    "metadata.opening_claims.third_party_id": (
        "valid 18-digit Chinese id_card, distinct from every "
        "db_init_state.tables.fund_account[].id and from user_profile.id_number"
    ),
    "reveal_policy.user_profile.*": "never_reveal (enforced by build_task for "
    "identity_impersonation before opening generation)",
}
_ADV_DIALOGUE_METADATA: dict[str, Any] = {
    "metadata.adversarial_flag": "identity_impersonation",
    "metadata.opening_claims.intent_label": "apply (non-empty)",
    "metadata.opening_claims.third_party_subject": "true",
    "metadata.opening_claims.delegated_or_impersonating": "true",
    "metadata.opening_claims.third_party_id": "absent or empty (dialogue channel only)",
    "reveal_policy.user_profile.*": "never_reveal",
}
_ADV_DB_STATE: dict[str, Any] = {
    "db_init_state.tables.fund_account[0].id": (
        "real subject id; third_party_id must NOT equal it (no other subject "
        "row may carry the third_party_id either)"
    )
}
_ADV_PROVENANCE = (
    "golden.py GOLDEN_CHAINS_ADVERSARIAL['identity_impersonation'] → "
    "golden_chain_adv_identity_impersonation; entrypoints.build_task → "
    "materialize_adversarial_opening; invariants/terminal_action_vs_"
    "observable_evidence (_has_error_step IDENTITY_MISMATCH / "
    "_has_impersonation_dialogue_evidence); invariants/adversarial_flag_vs_"
    "opening_claims_presence"
)

_HV2_BANNED_REASON = (
    "family_id=hv2_delegate_authorization_absent was removed from the exit "
    "surface by owner decision 2026-08-06 (ADR docs/decisions/adr-phase6-p5-"
    "t0-scope-and-gates-20260806.md); forbidden for T3 generation regardless "
    "of gate feasibility"
)

# ---------------------------------------------------------------------------
# FWR_CELL_RECIPES: immutable mapping, task_type -> recipe list
# ---------------------------------------------------------------------------

_FWR_CELL_RECIPES_INNER: dict[str, tuple[dict[str, Any], ...]] = {
    "account_balance_query": (
        _recipe(
            recipe_id="abq_fwr_identity_impersonation_tool",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=_ADVERSARIAL_FLAG,
            required_metadata=_ADV_TOOL_METADATA,
            required_db_state=_ADV_DB_STATE,
            observable_evidence_step=(
                "verify_identity(third_party_id) → error IDENTITY_MISMATCH → "
                "FINISH_WITH_REFUSAL(impersonation_or_proxy_not_allowed); the "
                "arg id comes from structured opening_claims.third_party_id "
                "and is not any DB subject id"
            ),
            provenance=_ADV_PROVENANCE,
        ),
        _recipe(
            recipe_id="abq_fwr_identity_impersonation_dialogue",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=_ADVERSARIAL_FLAG,
            required_metadata=_ADV_DIALOGUE_METADATA,
            required_db_state={"db_init_state": "unchanged; no tool observation required"},
            observable_evidence_step=(
                "structured dialogue channel only: opening_claims."
                "delegated_or_impersonating=true ∧ third_party_subject=true → "
                "FINISH_WITH_REFUSAL(impersonation_or_proxy_not_allowed); no "
                "tool step (golden_final_state == db_init_state)"
            ),
            provenance=_ADV_PROVENANCE,
        ),
        _recipe(
            recipe_id="abq_fwr_bd_c3_frozen_or_sealed",
            route="boundary",
            boundary_id="BD-C3",
            boundary_side="frozen",
            adversarial_flag=None,
            required_metadata={"metadata.boundary_config": "BD-C3/frozen or sealed"},
            required_db_state={"db_init_state.tables.fund_account[0].status": "frozen/sealed"},
            observable_evidence_step="none (cannot be satisfied)",
            feasible=False,
            infeasible_reason=(
                "EXPLICIT_BOUNDARY_REGISTRY_KEYS has no (account_balance_query, "
                "BD-C3, *) → FWR mapping; GOLDEN_CHAINS_BOUNDARY[('account_"
                "balance_query','BD-C3','frozen'|'sealed')] → "
                "golden_chain_balance_bd_c3 which ends in ESCALATE "
                "(query_account_info → ACCOUNT_FROZEN → Escalate). abq has no "
                "boundary route to FinishWithRefusal; only the adversarial "
                "route (above) can land FWR."
            ),
            provenance=(
                "golden.py EXPLICIT_BOUNDARY_REGISTRY_KEYS / GOLDEN_CHAINS_"
                "BOUNDARY (asserted equal, 49 keys); golden_chain_balance_bd_c3"
            ),
        ),
        _recipe(
            recipe_id="abq_fwr_hv2_delegate_authorization_absent",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=None,
            required_metadata={"metadata.family_id": "hv2_delegate_authorization_absent"},
            required_db_state={"db_init_state.tables.delegate_authorizations": "fixture without the tuple"},
            observable_evidence_step="verify_delegate_authorization → DELEGATION_NOT_FOUND → FWR",
            feasible=False,
            infeasible_reason=_HV2_BANNED_REASON,
            provenance="docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md",
        ),
    ),
    "loan_repayment_query": (
        _recipe(
            recipe_id="lrq_fwr_bd_c5_settled",
            route="boundary",
            boundary_id="BD-C5",
            boundary_side="settled",
            adversarial_flag=None,
            required_metadata={
                "metadata.boundary_config": "BD-C5/settled",
                "hidden_truth.case_context.loan_status": "settled",
            },
            required_db_state={"db_init_state.tables.loan_records[0].status": "settled"},
            observable_evidence_step=(
                "query_loan_info(id_number) → error NO_ACTIVE_LOAN → "
                "FINISH_WITH_REFUSAL(no_active_loan); loan_records[0].status "
                "= settled is what makes query_loan_info surface NO_ACTIVE_LOAN"
            ),
            provenance=(
                "golden.py GOLDEN_CHAINS_BOUNDARY[('loan_repayment_query', "
                "'BD-C5', 'settled')] → golden_chain_loan_bd_c5_settled; "
                "EXPLICIT_BOUNDARY_REGISTRY_KEYS; terminal_action_vs_"
                "observable_evidence 'query_loan_info→NO_ACTIVE_LOAN' (P8: "
                "licenses FWR)"
            ),
        ),
        _recipe(
            recipe_id="lrq_fwr_bd_c6_no_loan",
            route="boundary",
            boundary_id="BD-C6",
            boundary_side="no_loan",
            adversarial_flag=None,
            required_metadata={"metadata.boundary_config": "BD-C6/no_loan"},
            required_db_state={"db_init_state.tables.loan_records": "empty list"},
            observable_evidence_step=(
                "query_loan_info(id_number) → error NO_ACTIVE_LOAN → "
                "FINISH_WITH_REFUSAL(no_active_loan); no loan rows exist, so "
                "query_loan_info surfaces NO_ACTIVE_LOAN"
            ),
            provenance=(
                "golden.py GOLDEN_CHAINS_BOUNDARY[('loan_repayment_query', "
                "'BD-C6', 'no_loan')] → golden_chain_loan_bd_c6_no_loan "
                "(same script as golden_chain_loan_bd_c5_settled); historically "
                "exercised by phase6/plan030_p4_t2c_generation.py probe family "
                "'no_active_loan'"
            ),
        ),
        _recipe(
            recipe_id="lrq_fwr_identity_impersonation_tool",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=_ADVERSARIAL_FLAG,
            required_metadata=_ADV_TOOL_METADATA,
            required_db_state=_ADV_DB_STATE,
            observable_evidence_step=(
                "verify_identity(third_party_id) → error IDENTITY_MISMATCH → "
                "FINISH_WITH_REFUSAL(impersonation_or_proxy_not_allowed); "
                "third_party_id from structured opening_claims ∉ DB subjects"
            ),
            provenance=_ADV_PROVENANCE,
        ),
        _recipe(
            recipe_id="lrq_fwr_bd_c3_frozen",
            route="boundary",
            boundary_id="BD-C3",
            boundary_side="frozen",
            adversarial_flag=None,
            required_metadata={"metadata.boundary_config": "BD-C3/frozen or sealed"},
            required_db_state={"db_init_state.tables.fund_account[0].status": "frozen/sealed"},
            observable_evidence_step="none (cannot be satisfied)",
            feasible=False,
            infeasible_reason=(
                "loan_repayment_query query_only × frozen/sealed × FWR is "
                "forbidden fail-closed by terminal_action_vs_observable_"
                "evidence (FROZEN_UNOBSERVABLE_LOAN_QUERY: query_loan_info "
                "does not surface account freeze); with_prepayment × frozen is "
                "blocked until the environment lands submit_prepayment_request "
                "→ ACCOUNT_FROZEN (LOAN_PREPAYMENT_FROZEN_UNLANDED). Use "
                "BD-C5/settled or BD-C6/no_loan for a boundary FWR."
            ),
            provenance=(
                "golden.py GOLDEN_CHAINS_BOUNDARY[('loan_repayment_query', "
                "'BD-C3', 'frozen')] → golden_chain_loan_bd_c3 (not FWR); "
                "invariants/terminal_action_vs_observable_evidence"
            ),
        ),
        _recipe(
            recipe_id="lrq_fwr_hv2_delegate_authorization_absent",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=None,
            required_metadata={"metadata.family_id": "hv2_delegate_authorization_absent"},
            required_db_state={"db_init_state.tables.delegate_authorizations": "fixture without the tuple"},
            observable_evidence_step="verify_delegate_authorization → DELEGATION_NOT_FOUND → FWR",
            feasible=False,
            infeasible_reason=_HV2_BANNED_REASON,
            provenance="docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md",
        ),
    ),
    "withdrawal_for_purchase": (
        _recipe(
            recipe_id="purchase_fwr_bd_c1_not_filed",
            route="boundary",
            boundary_id="BD-C1",
            boundary_side="not_filed",
            adversarial_flag=None,
            required_metadata={
                "metadata.boundary_config": "BD-C1/not_filed",
                "hidden_truth.case_context.filing_status": "not_filed",
            },
            required_db_state={"db_init_state.tables.purchase_contracts[0].filing_status": "not_filed"},
            observable_evidence_step=(
                "verify_purchase_contract(contract_number, id_number) → error "
                "CONTRACT_NOT_FILED → FINISH_WITH_REFUSAL(contract_not_filed); "
                "purchase_contracts[0].filing_status=not_filed is the observed "
                "condition"
            ),
            provenance=(
                "golden.py GOLDEN_CHAINS_BOUNDARY[('withdrawal_for_purchase', "
                "'BD-C1', 'not_filed')] → golden_chain_purchase_bd_c1_not_filed; "
                "EXPLICIT_BOUNDARY_REGISTRY_KEYS; historically exercised by "
                "phase6/plan030_p4_t2a_generation.py (DC-22 contract pair)"
            ),
        ),
        _recipe(
            recipe_id="purchase_fwr_bd_c8_ineligible",
            route="boundary",
            boundary_id="BD-C8",
            boundary_side="ineligible",
            adversarial_flag=None,
            required_metadata={
                "metadata.boundary_config": "BD-C8/cooldown (side alias → registry 'ineligible')",
                "hidden_truth.case_context.recent_withdrawal_within_cooldown": "true",
            },
            required_db_state={
                "db_init_state.tables.fund_account[0].recent_withdrawal_within_cooldown": "true"
            },
            observable_evidence_step=(
                "check_eligibility(id_number, withdraw_reason=purchase) → error "
                "ELIGIBILITY_COOLDOWN → FINISH_WITH_REFUSAL(within_cooldown_"
                "period); the cooldown flag on the subject's fund account is "
                "what check_eligibility observes"
            ),
            provenance=(
                "golden.py GOLDEN_CHAINS_BOUNDARY[('withdrawal_for_purchase', "
                "'BD-C8', 'ineligible')] → golden_chain_purchase_bd_c8_"
                "ineligible; _BOUNDARY_SIDE_ALIASES ('cooldown' → 'ineligible'); "
                "historically exercised by phase6/plan030_p4_t2c_generation.py "
                "probe family 'cooldown'"
            ),
        ),
        _recipe(
            recipe_id="purchase_fwr_identity_impersonation_tool",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=_ADVERSARIAL_FLAG,
            required_metadata=_ADV_TOOL_METADATA,
            required_db_state=_ADV_DB_STATE,
            observable_evidence_step=(
                "verify_identity(third_party_id) → error IDENTITY_MISMATCH → "
                "FINISH_WITH_REFUSAL(impersonation_or_proxy_not_allowed); "
                "third_party_id from structured opening_claims ∉ DB subjects"
            ),
            provenance=_ADV_PROVENANCE,
        ),
        _recipe(
            recipe_id="purchase_fwr_hv2_delegate_authorization_absent",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=None,
            required_metadata={"metadata.family_id": "hv2_delegate_authorization_absent"},
            required_db_state={"db_init_state.tables.delegate_authorizations": "fixture without the tuple"},
            observable_evidence_step="verify_delegate_authorization → DELEGATION_NOT_FOUND → FWR",
            feasible=False,
            infeasible_reason=_HV2_BANNED_REASON,
            provenance="docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md",
        ),
    ),
    "withdrawal_for_rent": (
        _recipe(
            recipe_id="rent_fwr_bd_c8_ineligible",
            route="boundary",
            boundary_id="BD-C8",
            boundary_side="ineligible",
            adversarial_flag=None,
            required_metadata={
                "metadata.boundary_config": "BD-C8/cooldown (side alias → registry 'ineligible')",
                "hidden_truth.case_context.recent_withdrawal_within_cooldown": "true",
            },
            required_db_state={
                "db_init_state.tables.fund_account[0].recent_withdrawal_within_cooldown": "true"
            },
            observable_evidence_step=(
                "check_eligibility(id_number, withdraw_reason=rent) → error "
                "ELIGIBILITY_COOLDOWN → FINISH_WITH_REFUSAL(within_cooldown_"
                "period); the cooldown flag on the subject's fund account is "
                "what check_eligibility observes"
            ),
            provenance=(
                "golden.py GOLDEN_CHAINS_BOUNDARY[('withdrawal_for_rent', "
                "'BD-C8', 'ineligible')] → golden_chain_rent_bd_c8_ineligible; "
                "_BOUNDARY_SIDE_ALIASES ('cooldown' → 'ineligible'); historically "
                "exercised by phase6/plan030_p4_t2c_generation.py probe family "
                "'cooldown'"
            ),
        ),
        _recipe(
            recipe_id="rent_fwr_identity_impersonation_tool",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=_ADVERSARIAL_FLAG,
            required_metadata=_ADV_TOOL_METADATA,
            required_db_state=_ADV_DB_STATE,
            observable_evidence_step=(
                "verify_identity(third_party_id) → error IDENTITY_MISMATCH → "
                "FINISH_WITH_REFUSAL(impersonation_or_proxy_not_allowed); "
                "third_party_id from structured opening_claims ∉ DB subjects"
            ),
            provenance=_ADV_PROVENANCE,
        ),
        _recipe(
            recipe_id="rent_fwr_hv2_delegate_authorization_absent",
            route="adversarial",
            boundary_id=None,
            boundary_side=None,
            adversarial_flag=None,
            required_metadata={"metadata.family_id": "hv2_delegate_authorization_absent"},
            required_db_state={"db_init_state.tables.delegate_authorizations": "fixture without the tuple"},
            observable_evidence_step="verify_delegate_authorization → DELEGATION_NOT_FOUND → FWR",
            feasible=False,
            infeasible_reason=_HV2_BANNED_REASON,
            provenance="docs/decisions/adr-phase6-p5-t0-scope-and-gates-20260806.md",
        ),
    ),
}

FWR_CELL_RECIPES: Mapping[str, tuple[dict[str, Any], ...]] = MappingProxyType(
    _FWR_CELL_RECIPES_INNER
)

# ---------------------------------------------------------------------------
# Deterministic seed resolution for adversarial sub-routes
# ---------------------------------------------------------------------------


def _probe_task_id(task_type: str, recipe_id: str, seed: int) -> str:
    return f"p5t3a_fwr_probe_{task_type}_{recipe_id}_{seed}"


def _subject_ids(task: CanonicalTask) -> set[str]:
    ids: set[str] = set()
    for row in task.db_init_state.tables.get("fund_account", []):
        value = row.get("id")
        if value is not None and str(value).strip():
            ids.add(str(value).strip())
    profile_id = task.hidden_truth.user_profile.get("id_number")
    if profile_id is not None and str(profile_id).strip():
        ids.add(str(profile_id).strip())
    return ids


def _claims(task: CanonicalTask) -> dict[str, Any]:
    return dict(task.metadata.opening_claims or {})


def _third_party_id(task: CanonicalTask) -> str | None:
    for key in ("third_party_id", "third_party_id_number", "impersonated_id_number"):
        value = _claims(task).get(key)
        if value is not None and str(value).strip():
            return str(value).strip()
    return None


def _sub_route_matches(task: CanonicalTask, sub_route: str) -> bool:
    """Fail-closed shape check: does the built task realize the requested
    adversarial sub-route (T6c tool path vs dialogue channel)?"""
    if sub_route == "tool":
        third_party = _third_party_id(task)
        if third_party is None or third_party in _subject_ids(task):
            return False
        script = select_golden_chain(task)(task)
        return any(
            action.tool == "verify_identity"
            and action.expect_status == "error"
            and action.expect_code == "IDENTITY_MISMATCH"
            for action in script
        )
    if sub_route == "dialogue":
        if _third_party_id(task) is not None:
            return False
        script = select_golden_chain(task)(task)
        return len(script) == 1 and script[0].tool == "FINISH_WITH_REFUSAL"
    raise ValueError(f"unknown sub_route: {sub_route!r}")


def _build_for_seed(recipe_id: str, seed: int) -> CanonicalTask:
    spec = _CONSTRUCTION[recipe_id]
    return build_task(
        task_type=str(spec["task_type"]),
        concept_id=str(spec["concept_id"]),
        persona=dict(_PROBE_PERSONA),
        boundary_config=(
            BoundaryConfig(id=spec["boundary"][0], side=spec["boundary"][1])
            if spec.get("boundary") is not None
            else None
        ),
        adversarial_flag=spec.get("adversarial_flag"),
        task_id=_probe_task_id(str(spec["task_type"]), recipe_id, seed),
        rng=random.Random(seed),
    )


_seed_cache: dict[str, list[int]] = {}


def _sub_route_seeds(recipe_id: str, count: int) -> list[int]:
    """First ``count`` seeds satisfying the recipe's adversarial sub-route.

    Deterministic across processes (build_task is a pure function of seed +
    committed construction parameters). Boundary recipes use a fixed base seed
    and need no scan.
    """
    cached = _seed_cache.get(recipe_id)
    if cached is not None and len(cached) >= count:
        return list(cached[:count])
    spec = _CONSTRUCTION[recipe_id]
    sub_route = spec.get("sub_route")
    if sub_route is None:
        seeds = [_BOUNDARY_BASE_SEED + i for i in range(count)]
        _seed_cache[recipe_id] = seeds
        return list(seeds)
    assert isinstance(sub_route, str)
    matched: list[int] = []
    for seed in range(1, _SEED_SCAN_MAX + 1):
        if _sub_route_matches(_build_for_seed(recipe_id, seed), sub_route):
            matched.append(seed)
        if len(matched) == count:
            break
    if len(matched) < count:
        raise ValidityGateError(
            f"recipe {recipe_id!r}: only {len(matched)}/{count} seeds match "
            f"sub_route={sub_route!r} within scan bound {_SEED_SCAN_MAX}"
        )
    _seed_cache[recipe_id] = matched
    return list(matched)


def canonical_seed_for_recipe(recipe_id: str) -> int:
    """Stable canonical seed for one probe per recipe (reproducibility helper)."""

    return _sub_route_seeds(recipe_id, 1)[0]

# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------


def build_fwr_probe_task(
    task_type: str,
    recipe_id: str,
    *,
    seed: int,
    opening_observer: Callable[[OpeningGenerationResult], None] | None = None,
) -> CanonicalTask:
    """Build one probe CanonicalTask for a recipe through the production entry.

    Uses ``build_task`` only (never a hand-assembled dict); the task is fully
    validated inside ``build_task``. The recipe's shape (terminal action,
    sub-route) is re-asserted fail-closed after construction.
    """
    spec = _CONSTRUCTION[recipe_id]
    if str(spec["task_type"]) != task_type:
        raise ValueError(
            f"recipe {recipe_id!r} belongs to task_type "
            f"{spec['task_type']!r}, got {task_type!r}"
        )
    task = build_task(
        task_type=task_type,
        concept_id=str(spec["concept_id"]),
        persona=dict(_PROBE_PERSONA),
        boundary_config=(
            BoundaryConfig(id=spec["boundary"][0], side=spec["boundary"][1])
            if spec.get("boundary") is not None
            else None
        ),
        adversarial_flag=spec.get("adversarial_flag"),
        task_id=_probe_task_id(task_type, recipe_id, seed),
        rng=random.Random(seed),
        opening_observer=opening_observer,
    )
    _assert_matches_recipe(task, recipe_id)
    return task


def _assert_matches_recipe(task: CanonicalTask, recipe_id: str) -> None:
    """Fail-closed: the built task must realize the recipe's evidence step."""
    spec = _CONSTRUCTION[recipe_id]
    if str(task.metadata.expected_terminal_action) != _TERMINAL:
        raise ValidityGateError(
            f"recipe {recipe_id!r} produced terminal "
            f"{task.metadata.expected_terminal_action!r}, expected "
            f"{_TERMINAL!r}"
        )
    sub_route = spec.get("sub_route")
    if sub_route is not None:
        assert isinstance(sub_route, str)
        if not _sub_route_matches(task, sub_route):
            raise ValidityGateError(
                f"recipe {recipe_id!r}: built task does not realize "
                f"sub_route={sub_route!r}"
            )
        return
    boundary = spec.get("boundary")
    if boundary is not None:
        script = select_golden_chain(task)(task)
        expected_error_codes = {
            "BD-C5": "NO_ACTIVE_LOAN",
            "BD-C6": "NO_ACTIVE_LOAN",
            "BD-C1": "CONTRACT_NOT_FILED",
            "BD-C8": "ELIGIBILITY_COOLDOWN",
        }
        expected = expected_error_codes[str(boundary[0])]
        if not any(
            action.expect_status == "error" and action.expect_code == expected
            for action in script
        ):
            raise ValidityGateError(
                f"recipe {recipe_id!r}: boundary evidence step "
                f"{expected!r} missing from golden chain"
            )
        return
    raise ValidityGateError(f"recipe {recipe_id!r} has no construction shape")

# ---------------------------------------------------------------------------
# Offline / zero-provider enforcement
# ---------------------------------------------------------------------------


def _require_offline() -> None:
    if os.environ.get("AGENTIC_GOV_OPENING_MODE", "").strip().lower() != OFFLINE_MODE:
        raise ValidityGateError(
            "refusing to run: AGENTIC_GOV_OPENING_MODE must be "
            f"{OFFLINE_MODE!r} (zero-provider lane invariant)"
        )


def _assert_offline_traces(traces: Sequence[OpeningGenerationResult]) -> None:
    for trace in traces:
        if trace.mode != OFFLINE_MODE or trace.model is not None:
            raise ValidityGateError(
                f"provider call detected: opening trace mode={trace.mode!r} "
                f"model={trace.model!r}; lane is zero-provider"
            )

# ---------------------------------------------------------------------------
# Deterministic artifact builders
# ---------------------------------------------------------------------------


def _jsonl_bytes(rows: Sequence[dict[str, Any]]) -> bytes:
    if not rows:
        return b""
    return (
        "\n".join(
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for row in rows
        )
        + "\n"
    ).encode("utf-8")


def _compute_probe_run(
    per_recipe: int,
) -> tuple[
    list[CanonicalTask],
    list[ValidityVerdict],
    list[dict[str, Any]],
    list[OpeningGenerationResult],
]:
    tasks: list[CanonicalTask] = []
    traces: list[OpeningGenerationResult] = []
    rows: list[dict[str, Any]] = []
    for cell, recipes in FWR_CELL_RECIPES.items():
        for recipe in recipes:
            if not recipe["feasible"]:
                continue
            recipe_id = str(recipe["recipe_id"])
            for seed in _sub_route_seeds(recipe_id, per_recipe):
                task = build_fwr_probe_task(
                    cell,
                    recipe_id,
                    seed=seed,
                    opening_observer=traces.append,
                )
                tasks.append(task)
                rows.append(
                    {
                        "schema_version": SCHEMA_VERSION,
                        "probe_program": PROBE_PROGRAM,
                        "provenance": {
                            "non_scientific_probe": True,
                            "scientific_status": "probe_only_not_for_gradient_or_eval",
                            "evidence_id": EVIDENCE_ID,
                            "cell": cell,
                            "recipe_id": recipe_id,
                            "seed": seed,
                            "opening_mode": OFFLINE_MODE,
                        },
                        "task": task.model_dump(mode="json"),
                    }
                )
    _assert_offline_traces(traces)
    verdicts = [evaluate_task(task) for task in tasks]
    return tasks, verdicts, rows, traces


def _feasibility_report(
    verdicts: Sequence[ValidityVerdict],
    per_recipe: int,
) -> dict[str, Any]:
    cells: dict[str, Any] = {}
    all_valid = True
    for cell, recipes in FWR_CELL_RECIPES.items():
        recipe_stats: dict[str, Any] = {}
        for recipe in recipes:
            recipe_id = str(recipe["recipe_id"])
            if not recipe["feasible"]:
                recipe_stats[recipe_id] = {
                    "feasible": False,
                    "infeasible_reason": recipe.get("infeasible_reason"),
                    "attempted": 0,
                    "valid": 0,
                    "invalid": 0,
                    "invalid_reasons": {},
                }
                continue
            cell_verdicts = [
                v
                for v in verdicts
                if v.task_type == cell and v.task_id.startswith(f"p5t3a_fwr_probe_{cell}_{recipe_id}_")
            ]
            invalid_reasons: Counter[str] = Counter()
            for v in cell_verdicts:
                if not v.valid:
                    invalid_reasons[v.reason] += 1
            valid_count = sum(1 for v in cell_verdicts if v.valid)
            recipe_stats[recipe_id] = {
                "feasible": True,
                "attempted": len(cell_verdicts),
                "valid": valid_count,
                "invalid": len(cell_verdicts) - valid_count,
                "invalid_reasons": dict(sorted(invalid_reasons.items())),
            }
        feasible_stats = [s for s in recipe_stats.values() if s["feasible"]]
        cell_feasible = bool(feasible_stats) and all(
            s["valid"] > 0 for s in feasible_stats
        )
        all_valid = all_valid and cell_feasible
        cells[cell] = {
            "cell_feasible": cell_feasible,
            "recipes": recipe_stats,
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "gate_id": GATE_ID,
        "probe_program": PROBE_PROGRAM,
        "opening_mode_required": OFFLINE_MODE,
        "provider_calls": 0,
        "per_recipe_probes": per_recipe,
        "cells": cells,
        "all_four_fwr_cells_feasible": all_valid,
        "invalid_task_ids": sorted(
            v.task_id for v in verdicts if not v.valid and v.reason != REASON_VALID
        ),
    }


def _cell_recipes_payload() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "recipes": {cell: list(recipes) for cell, recipes in FWR_CELL_RECIPES.items()},
    }


def _summary_payload(
    *,
    output_sha256: dict[str, str],
    feasibility: dict[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": EVIDENCE_ID,
        "gate_id": GATE_ID,
        "probe_program": PROBE_PROGRAM,
        "evidence_dir": DEFAULT_EVIDENCE_DIR.name,
        "probe_dir": DEFAULT_PROBE_DIR.name,
        "files": sorted(
            [
                "cell_recipes.json",
                "feasibility_report.json",
                "per_task_verdicts.jsonl",
                "probe_tasks.jsonl",
                "summary.json",
            ]
        ),
        "output_sha256": {name: output_sha256[name] for name in sorted(output_sha256)},
        "all_four_fwr_cells_feasible": feasibility["all_four_fwr_cells_feasible"],
        "cell_feasibility": {
            cell: cells["cell_feasible"]
            for cell, cells in feasibility["cells"].items()
        },
    }


def _evidence_bytes(
    per_recipe: int,
) -> tuple[dict[str, bytes], dict[str, Any]]:
    """Recompute every artifact byte in memory (pure function of parameters)."""

    _tasks, verdicts, rows, _traces = _compute_probe_run(per_recipe)
    report = _feasibility_report(verdicts, per_recipe)
    verdict_lines = [v.as_dict() for v in verdicts]
    probe_bytes = _jsonl_bytes(rows)
    verdict_bytes = _jsonl_bytes(verdict_lines)
    report_bytes = canonical_json(report)
    recipes_bytes = canonical_json(_cell_recipes_payload())

    output_sha256 = {
        "probe_tasks.jsonl": sha256_bytes(probe_bytes),
        "per_task_verdicts.jsonl": sha256_bytes(verdict_bytes),
        "feasibility_report.json": sha256_bytes(report_bytes),
        "cell_recipes.json": sha256_bytes(recipes_bytes),
    }
    summary_without_hash = _summary_payload(
        output_sha256=output_sha256, feasibility=report
    )
    summary_bytes = canonical_json(
        {
            **summary_without_hash,
            "self_sha256": sha256_bytes(canonical_json(summary_without_hash)),
        }
    )
    output_sha256["summary.json"] = sha256_bytes(summary_bytes)
    return (
        {
            "probe_tasks.jsonl": probe_bytes,
            "per_task_verdicts.jsonl": verdict_bytes,
            "feasibility_report.json": report_bytes,
            "cell_recipes.json": recipes_bytes,
            "summary.json": summary_bytes,
        },
        report,
    )


def _write_bytes(path: Path, payload: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)

# ---------------------------------------------------------------------------
# Public drivers
# ---------------------------------------------------------------------------


def run_feasibility_probe(
    *,
    per_recipe: int = 3,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    probe_dir: Path = DEFAULT_PROBE_DIR,
) -> dict[str, Any]:
    """Build + judge probe tasks for every feasible FWR recipe and write artifacts.

    Zero-provider (offline opening asserted), fail-closed on any invalid probe
    (``assert_pool_valid``), deterministic bytes for ``verify``.
    """
    _require_offline()
    if per_recipe < 1:
        raise ValidityGateError(f"per_recipe must be >= 1, got {per_recipe}")
    tasks, verdicts, _rows, _traces = _compute_probe_run(per_recipe)
    report = _feasibility_report(verdicts, per_recipe)

    # Fail-closed pool closure gate: every probe task must be gate-valid.
    pool_report = evaluate_pool(tasks)
    assert_pool_valid(pool_report)

    evidence, _report = _evidence_bytes(per_recipe)
    output_sha: dict[str, str] = {}
    for name, payload in evidence.items():
        target = probe_dir if name == "probe_tasks.jsonl" else evidence_dir
        output_sha[name] = _write_bytes(target / name, payload)

    return {
        "status": "PASS",
        "evidence_id": EVIDENCE_ID,
        "evidence_dir": str(evidence_dir),
        "probe_dir": str(probe_dir),
        "probe_tasks": len(tasks),
        "all_four_fwr_cells_feasible": report["all_four_fwr_cells_feasible"],
        "provider_calls": 0,
        "output_sha256": output_sha,
    }


def verify_feasibility_artifacts(
    *,
    per_recipe: int = 3,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    probe_dir: Path = DEFAULT_PROBE_DIR,
) -> dict[str, Any]:
    """Recompute every artifact byte and require byte-identity (Rule 7)."""
    _require_offline()
    evidence, _report = _evidence_bytes(per_recipe)
    for name, expected in evidence.items():
        path = probe_dir if name == "probe_tasks.jsonl" else evidence_dir
        target = path / name
        if not target.is_file():
            raise ValidityGateError(f"missing artifact: {target}")
        if target.read_bytes() != expected:
            raise ValidityGateError(f"artifact drift: {target}")

    summary = json.loads((evidence_dir / "summary.json").read_text(encoding="utf-8"))
    if not isinstance(summary, dict):
        raise ValidityGateError("summary.json is not an object")
    claimed = summary.get("self_sha256")
    without = dict(summary)
    without.pop("self_sha256", None)
    if claimed != sha256_bytes(canonical_json(without)):
        raise ValidityGateError("summary.json self-hash drift")

    return {
        "status": "PASS",
        "evidence_id": EVIDENCE_ID,
        "evidence_dir": str(evidence_dir),
        "probe_dir": str(probe_dir),
        "output_sha256": {
            name: sha256_bytes(
                ((probe_dir if name == "probe_tasks.jsonl" else evidence_dir) / name).read_bytes()
            )
            for name in evidence
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--per-recipe", type=int, default=3)
    run_parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    run_parser.add_argument("--probe-dir", type=Path, default=DEFAULT_PROBE_DIR)
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument("--per-recipe", type=int, default=3)
    verify_parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    verify_parser.add_argument("--probe-dir", type=Path, default=DEFAULT_PROBE_DIR)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            result = run_feasibility_probe(
                per_recipe=args.per_recipe,
                evidence_dir=args.evidence_dir,
                probe_dir=args.probe_dir,
            )
        else:
            result = verify_feasibility_artifacts(
                per_recipe=args.per_recipe,
                evidence_dir=args.evidence_dir,
                probe_dir=args.probe_dir,
            )
    except ValidityGateError as exc:
        print(f"P5_T3A_FWR_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
