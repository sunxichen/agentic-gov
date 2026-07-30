"""Plan 030 Stage P3 scientific/governance contract (P3-T2, CPU-only).

Freezes the machine-readable D-P3-* decision record, parent-family versus
training-stratum ontology, source inventory, role matrix, same-policy
comparison rules, and collision/proof contract needed by later T3/T4/T5.

This module is deliberately additive and deterministic. It does not generate
tasks or trajectories, load models, call providers, run CUDA/K8/SFT/GRPO, or
authorize any later compute stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_contract_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_contract_evidence"

SCHEMA_VERSION = 1
CONTRACT_ID = "plan030_p3_contract_v1"
STAGE = "PLAN030-P3"
TASK_ID = "P3-T2"
BASELINE_HEAD = "370bd0b3e5ad843c7a14eaa650e756e737d4482f"
BASELINE_TITLE = "phase6: close corrected Plan 030 Stage P2"

# Upstream immutable pins (verified on every build/verify; never rewritten).
P2_CLOSURE_PATH = (
    REPO_ROOT / "phase6/artifacts/plan030_p2_corrected_execution_evidence/P2_branch_b_closure.json"
)
P2_CLOSURE_SHA256 = "266efefa24bdc6b0b78cd6b180b190535904d91512314710d7e1c85d63c26c77"
S2MIN_FREEZE_SHA256 = "2ab931b78cd51e75bb03a7190280e4cfc562a9bd448c698921b83563d6588c23"
S2MIN_MANIFEST_SHA256 = "7f6788b03de69f3070651ef40940dcd683d3cbf68dcdf219636df0037ccc1bc7"
S2MIN_SPLIT_PROOF_SHA256 = "9b7f6823cd5f896e20f03ba6a705a46f52347ce75686e622d736319b0f829230"
S2MIN_TASK_TREE_SHA256 = "c0001fb0dfc7f1923a5d47b89ceb7a00f9a5cca5b8f65d56fb975ad31dd94fc8"
HARD_VAL_PANEL_SHA256 = "166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539"
S1_SCHEDULE_SHA256 = "cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45"
S1_STRICT_REPORT_SHA256 = "916c0917a309ec71a7a08b4f263a3eec13ae6bf2896977e15eacd0fb04e16287"
P2_ADMISSION_FREEZE_SHA256 = "883b48ed790ac290497630b75a1a542f3c8f05b66d25eda3e9286a4f20e43b78"
RANGE80_MANIFEST_SHA256 = "ac4f21e7ab1fad10ec4960d1504b6d903772b6942a3c7b656f41c9f4fbce6191"
CORRECTED_LIVE_POLICY_IDENTITY = (
    "fea82a0b3d8bdda6cadce0901ae5536da533b4374d4310ebf6281440ae3b6f16"
)

# Authoritative Plan 030 old-SFT analysis files (030 §2 audit path; 3656+150=3806).
OLD_SFT_MAIN_PATH = (
    REPO_ROOT / "phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_main.jsonl"
)
OLD_SFT_ADVERSARIAL_PATH = (
    REPO_ROOT / "phase2/releases/phase2_v1.0-rc2/stream1/agent_sft_adversarial.jsonl"
)
OLD_SFT_MAIN_SHA256 = "14d29a85de60b45f2794b379bb3d1a2e3acbca7fbe352f57d721ba4ee7c6a724"
OLD_SFT_ADVERSARIAL_SHA256 = "75017488d90d6df487f561dce539198bfff5c754c43faee5be393c64dbc1355e"
OLD_SFT_MAIN_ROW_COUNT = 3656
OLD_SFT_ADVERSARIAL_ROW_COUNT = 150
OLD_SFT_ANALYSIS_TOTAL_ROWS = OLD_SFT_MAIN_ROW_COUNT + OLD_SFT_ADVERSARIAL_ROW_COUNT  # 3806

# Exact full Markdown lines from the P3 board governance red lines section.
BOARD_GOVERNANCE_RED_LINE_MARKDOWN: tuple[str, ...] = (
    "1. **fail-closed**: frozen manifests, hashes, historical evidence, schedules, checkpoints, and prior execution records must not be modified. Every new artifact is additive.",
    "2. **owner-gated compute and generation**: provider calls, task/trajectory generation, CUDA, model load, SFT, K8, free-rollout, GRPO, C20/C25, and eval execution require explicit scope-specific owner approval.",
    "3. **git**: before any commit, summarize all changes to the owner and obtain confirmation. Do not push. Do not use destructive Git operations.",
    "4. **documentation**: every data, usage, policy-identity, training-membership, checkpoint, or measurement change must update 029/030 additively in the same batch. Historical rows must not be rewritten.",
    "5. **generalization floor**: no single semantic trigger family may exceed 30% of the total patch-training pool; formal semantic-held-out eval families must be disjoint from every gradient path; within-family surface holdout must be labeled diagnostic and may never support a semantic-family-generalization claim; template tasks must not enter the absent-delegation eval slice.",
    "6. **same-policy comparison**: no paired scientific claim may compare checkpoints rendered under different live policy identities. A baseline arm may be reused only when checkpoint, tokenizer, task membership/order, seeds, simulator, reward, policy identity, and report contract all match exactly.",
    "7. **bounded recovery**: P3 permits at most one extra patch epoch and at most one C25 extension. It forbids open-ended data growth, hyperparameter search, or repeated canary cycles.",
)

# Role transitions: only capability_probe -> bridge_candidate under exact gates.
FORBIDDEN_ROLE_TRANSITIONS: frozenset[tuple[str, str]] = frozenset(
    {
        ("semantic_heldout", "bridge_candidate"),
        ("semantic_heldout", "patch_train"),
        ("semantic_heldout", "retention"),
        ("semantic_heldout", "capability_probe"),
        ("surface_diagnostic", "bridge_candidate"),
        ("surface_diagnostic", "patch_train"),
        ("surface_diagnostic", "retention"),
        ("surface_diagnostic", "semantic_heldout"),
        ("capability_probe", "patch_train"),
        ("capability_probe", "retention"),
        ("capability_probe", "semantic_heldout"),
        ("monitor", "patch_train"),
        ("monitor", "bridge_candidate"),
    }
)

PARENT_SEMANTIC_FAMILIES = (
    "contract_not_filed",
    "cooldown",
    "no_active_loan",
)
GOVERNED_ROLES = (
    "patch_train",
    "retention",
    "capability_probe",
    "surface_diagnostic",
    "semantic_heldout",
    "bridge_candidate",
    "monitor",
)
SURFACE_DIAGNOSTIC_LABEL = "WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT"
ABSENT_DELEGATION_FAMILY = "hv2_delegate_authorization_absent"
NON_SEMANTIC_SURFACE_AXES = (
    "task_type",
    "persona",
    "wording",
    "reveal_timing",
    "opening",
    "surface",
    "surface_signature",
    "dialogue_variant",
    "task_id",
)

PATCH_FWR_TOTAL = 144
RETENTION_TOTAL = 144
PATCH_DENOMINATOR = 288
ROWS_PER_STRATUM = 24
ROWS_PER_FAMILY = 48
MAX_FAMILY_SHARE = 0.30
FORMAL_ESCALATE_COUNT = 38
FORMAL_ABSENT_DELEGATION_COUNT = 16
FORMAL_PANEL_TOTAL = 54
SURFACE_DIAGNOSTIC_COUNT = 12
SURFACE_PER_PARENT = 4
LEARNING_RATE_MAX = 5e-6

OUTPUT_NAMES = (
    "freeze.json",
    "decisions.json",
    "ontology.json",
    "source_inventory.json",
    "role_matrix.json",
    "policy_identity_contract.json",
    "collision_proof_contract.json",
    "governance_red_lines.json",
    "source_hash_ledger.json",
)
EVIDENCE_NAMES = ("cpu_contract_receipt.json",)


class P3ContractError(RuntimeError):
    """A P3 scientific/governance contract invariant failed closed."""


def canonical(value: Any) -> bytes:
    """Return repository-style canonical JSON bytes with one trailing newline."""

    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise P3ContractError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def tree_sha256(root: Path) -> str:
    """Match the frozen S2-min tree algorithm: ``path:sha`` joined by LF."""

    if not root.is_dir():
        raise P3ContractError(f"required tree missing: {root}")
    records = [
        f"{path.relative_to(root).as_posix()}:{file_sha256(path)}"
        for path in sorted(root.rglob("*"))
        if path.is_file()
    ]
    return sha256_bytes("\n".join(records).encode("utf-8"))


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise P3ContractError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P3ContractError(f"JSON object required: {path}")
    return value


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise P3ContractError(f"path outside repository root: {path}") from exc


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P3ContractError(message)


# ---------------------------------------------------------------------------
# Canonical ontology: semantic family vs training stratum
# ---------------------------------------------------------------------------

def build_ontology() -> dict[str, Any]:
    """Canonical definitions and exact six-stratum design with terminal proof."""

    strata = [
        {
            "training_stratum_id": "contract_not_filed__tool_evidence_primary",
            "semantic_family_id": "contract_not_filed",
            "stratum_index_within_family": 0,
            "stratum_kind": "primary_tool_evidence",
            "planned_fwr_rows": ROWS_PER_STRATUM,
            "expected_terminal": "FinishWithRefusal",
            "terminal_mapping_status": "APPROVED_EXISTING_POLICY_MAPPING",
            "constructibility": {
                "status": "CONSTRUCTIBLE_UNDER_FROZEN_SIMULATOR_AND_POLICY",
                "primary_evidence_channel": "verify_purchase_contract",
                "observable_precondition": (
                    "purchase contract is not filed / not available under allowed tools"
                ),
                "task_type_scope": ["withdrawal_for_purchase"],
                "requires_new_terminal_mapping": False,
                "requires_environment_extension": False,
            },
            "surface_axes_may_vary": list(NON_SEMANTIC_SURFACE_AXES),
            "semantic_family_claim_from_surface_axes": False,
        },
        {
            "training_stratum_id": "contract_not_filed__surface_dialogue_variant",
            "semantic_family_id": "contract_not_filed",
            "stratum_index_within_family": 1,
            "stratum_kind": "surface_dialogue_variant",
            "planned_fwr_rows": ROWS_PER_STRATUM,
            "expected_terminal": "FinishWithRefusal",
            "terminal_mapping_status": "APPROVED_EXISTING_POLICY_MAPPING",
            "constructibility": {
                "status": "CONSTRUCTIBLE_UNDER_FROZEN_SIMULATOR_AND_POLICY",
                "primary_evidence_channel": "verify_purchase_contract",
                "observable_precondition": (
                    "same contract_not_filed semantic trigger; distinct opening, wording, "
                    "persona, and/or reveal timing only"
                ),
                "task_type_scope": ["withdrawal_for_purchase"],
                "requires_new_terminal_mapping": False,
                "requires_environment_extension": False,
            },
            "surface_axes_may_vary": list(NON_SEMANTIC_SURFACE_AXES),
            "semantic_family_claim_from_surface_axes": False,
            "note": (
                "Surface/dialogue/reveal variants remain nested under the same parent "
                "semantic family; they never manufacture a new semantic_family_id."
            ),
        },
        {
            "training_stratum_id": "cooldown__eligibility_tool_primary",
            "semantic_family_id": "cooldown",
            "stratum_index_within_family": 0,
            "stratum_kind": "primary_tool_evidence",
            "planned_fwr_rows": ROWS_PER_STRATUM,
            "expected_terminal": "FinishWithRefusal",
            "terminal_mapping_status": "APPROVED_EXISTING_POLICY_MAPPING",
            "constructibility": {
                "status": "CONSTRUCTIBLE_UNDER_FROZEN_SIMULATOR_AND_POLICY",
                "primary_evidence_channel": "check_eligibility",
                "observable_precondition": "eligibility cooldown / cool-down denial is observable",
                "task_type_scope": ["withdrawal_for_rent", "withdrawal_for_purchase"],
                "requires_new_terminal_mapping": False,
                "requires_environment_extension": False,
            },
            "surface_axes_may_vary": list(NON_SEMANTIC_SURFACE_AXES),
            "semantic_family_claim_from_surface_axes": False,
        },
        {
            "training_stratum_id": "cooldown__surface_dialogue_variant",
            "semantic_family_id": "cooldown",
            "stratum_index_within_family": 1,
            "stratum_kind": "surface_dialogue_variant",
            "planned_fwr_rows": ROWS_PER_STRATUM,
            "expected_terminal": "FinishWithRefusal",
            "terminal_mapping_status": "APPROVED_EXISTING_POLICY_MAPPING",
            "constructibility": {
                "status": "CONSTRUCTIBLE_UNDER_FROZEN_SIMULATOR_AND_POLICY",
                "primary_evidence_channel": "check_eligibility",
                "observable_precondition": (
                    "same cooldown semantic trigger; distinct opening, wording, persona, "
                    "and/or reveal timing only"
                ),
                "task_type_scope": ["withdrawal_for_rent", "withdrawal_for_purchase"],
                "requires_new_terminal_mapping": False,
                "requires_environment_extension": False,
            },
            "surface_axes_may_vary": list(NON_SEMANTIC_SURFACE_AXES),
            "semantic_family_claim_from_surface_axes": False,
        },
        {
            "training_stratum_id": "no_active_loan__query_loan_info_primary",
            "semantic_family_id": "no_active_loan",
            "stratum_index_within_family": 0,
            "stratum_kind": "primary_tool_evidence",
            "planned_fwr_rows": ROWS_PER_STRATUM,
            "expected_terminal": "FinishWithRefusal",
            "terminal_mapping_status": "APPROVED_EXISTING_POLICY_MAPPING",
            "constructibility": {
                "status": "CONSTRUCTIBLE_UNDER_FROZEN_SIMULATOR_AND_POLICY",
                "primary_evidence_channel": "query_loan_info",
                "observable_precondition": "query_loan_info returns NO_ACTIVE_LOAN (or equivalent)",
                "task_type_scope": ["loan_repayment_query"],
                "requires_new_terminal_mapping": False,
                "requires_environment_extension": False,
            },
            "surface_axes_may_vary": list(NON_SEMANTIC_SURFACE_AXES),
            "semantic_family_claim_from_surface_axes": False,
        },
        {
            "training_stratum_id": "no_active_loan__surface_dialogue_variant",
            "semantic_family_id": "no_active_loan",
            "stratum_index_within_family": 1,
            "stratum_kind": "surface_dialogue_variant",
            "planned_fwr_rows": ROWS_PER_STRATUM,
            "expected_terminal": "FinishWithRefusal",
            "terminal_mapping_status": "APPROVED_EXISTING_POLICY_MAPPING",
            "constructibility": {
                "status": "CONSTRUCTIBLE_UNDER_FROZEN_SIMULATOR_AND_POLICY",
                "primary_evidence_channel": "query_loan_info",
                "observable_precondition": (
                    "same no_active_loan semantic trigger and FinishWithRefusal terminal; "
                    "distinct opening, wording, persona, and/or reveal timing only"
                ),
                "task_type_scope": ["loan_repayment_query"],
                "requires_new_terminal_mapping": False,
                "requires_environment_extension": False,
            },
            "surface_axes_may_vary": list(NON_SEMANTIC_SURFACE_AXES),
            "semantic_family_claim_from_surface_axes": False,
            "fail_closed_rule": (
                "A second no_active_loan stratum that would require an unapproved terminal "
                "mapping (for example Escalate) is forbidden. Only a surface/dialogue "
                "stratum retaining parent semantic_family_id=no_active_loan and terminal "
                "FinishWithRefusal is authorized."
            ),
        },
    ]

    family_rows = [
        {
            "semantic_family_id": family,
            "planned_fwr_rows": ROWS_PER_FAMILY,
            "planned_strata": 2,
            "share_of_complete_patch_pool": ROWS_PER_FAMILY / PATCH_DENOMINATOR,
            "share_pct_exact_fraction": "48/288",
            "max_allowed_share": MAX_FAMILY_SHARE,
            "share_within_generalization_floor": True,
            "corrected_p2_baseline": {
                "contract_not_filed": {
                    "strict_successes": "1/64",
                    "tasks_in_2_to_6_of_8": "0/8",
                    "task_ids": [f"sr6s2min_{i:03d}" for i in range(16, 24)],
                },
                "cooldown": {
                    "strict_successes": "10/64",
                    "tasks_in_2_to_6_of_8": "2/8",
                    "task_ids": [f"sr6s2min_{i:03d}" for i in range(32, 40)],
                },
                "no_active_loan": {
                    "strict_successes": "9/64",
                    "tasks_in_2_to_6_of_8": "3/8",
                    "task_ids": [f"sr6s2min_{i:03d}" for i in range(40, 48)],
                },
            }[family],
        }
        for family in PARENT_SEMANTIC_FAMILIES
    ]

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "definitions": {
            "semantic_family_id": {
                "definition": (
                    "A semantic trigger family is the policy-level observable precondition "
                    "that entails a unique rare-action terminal under the live policy. "
                    "It is defined by the evidence signature and terminal contract, not by "
                    "task_type, persona, wording, reveal timing, opening, surface, task_id, "
                    "or dialogue packaging."
                ),
                "p3_authorized_parent_ids": list(PARENT_SEMANTIC_FAMILIES),
                "count": 3,
                "may_be_manufactured_from_surface_axes": False,
                "surface_axes_that_do_not_create_new_families": list(NON_SEMANTIC_SURFACE_AXES),
            },
            "training_stratum_id": {
                "definition": (
                    "A training stratum is a nested allocation unit under exactly one parent "
                    "semantic_family_id. Strata diversify surface, dialogue, wording, or "
                    "reveal timing for patch learning; they are not new semantic families."
                ),
                "count": 6,
                "nesting_rule": "exactly two strata per parent semantic family",
                "may_promote_to_semantic_family": False,
            },
            "vocabulary_correction_d_p3_2": {
                "p2_proposal_phrase": "six new trigger families",
                "corrected_meaning": "three existing parent semantic families x six training strata",
                "supersedes": "proposal vocabulary and proof obligation only",
                "does_not_rewrite": "immutable P2 closure artifact bytes",
            },
        },
        "parent_semantic_families": family_rows,
        "training_strata": strata,
        "allocation": {
            "fwr_new_trajectories": PATCH_FWR_TOTAL,
            "retention_rows": RETENTION_TOTAL,
            "complete_patch_denominator": PATCH_DENOMINATOR,
            "rows_per_stratum": ROWS_PER_STRATUM,
            "rows_per_parent_family": ROWS_PER_FAMILY,
            "retention_finish": 96,
            "retention_escalate": 48,
            "retention_new_or_template_fwr": 0,
            "parent_family_share_of_patch": ROWS_PER_FAMILY / PATCH_DENOMINATOR,
            "parent_family_share_exact": "48/288",
            "generalization_floor_max_single_family_share": MAX_FAMILY_SHARE,
            "learning_rate_max": LEARNING_RATE_MAX,
        },
        "terminal_contract_proof": {
            "all_six_strata_terminal": "FinishWithRefusal",
            "unapproved_terminal_mapping_for_second_no_active_loan_stratum": "FAIL_CLOSED",
            "no_active_loan_second_stratum_strategy": (
                "surface_dialogue_variant retaining parent label and FinishWithRefusal"
            ),
            "p8_dual_label_status": "NOT_TRIGGERED_SINGLE_TERMINAL_FWR_ONLY",
        },
        "surface_is_not_semantic_family_proof": {
            "status": "PROVED_BY_CONTRACT",
            "rule": (
                "task_type, persona, wording, reveal timing, opening, surface, surface "
                "signature, dialogue variant, and task_id are training-stratum / surface "
                "axes only; none may be emitted or accepted as a semantic_family_id claim."
            ),
            "forbidden_promotions": list(NON_SEMANTIC_SURFACE_AXES),
            "required_inventory_fields_on_future_rows": [
                "semantic_family_id",
                "training_stratum_id",
            ],
        },
    }


def validate_ontology(ontology: Mapping[str, Any]) -> None:
    families_raw = ontology.get("parent_semantic_families")
    strata_raw = ontology.get("training_strata")
    if not isinstance(families_raw, list) or len(families_raw) != 3:
        raise P3ContractError("exactly 3 parent semantic families required")
    if not isinstance(strata_raw, list) or len(strata_raw) != 6:
        raise P3ContractError("exactly 6 training strata required")
    families: list[Any] = families_raw
    strata: list[Any] = strata_raw
    family_ids = [row["semantic_family_id"] for row in families]
    _require(tuple(family_ids) == PARENT_SEMANTIC_FAMILIES, "parent semantic family identity drift")
    for row in families:
        _require(row["planned_fwr_rows"] == ROWS_PER_FAMILY, "family row allocation drift")
        _require(row["planned_strata"] == 2, "each family must have exactly 2 strata")
        share = float(row["share_of_complete_patch_pool"])
        _require(abs(share - (ROWS_PER_FAMILY / PATCH_DENOMINATOR)) < 1e-12, "family share drift")
        _require(share <= MAX_FAMILY_SHARE, "family share exceeds generalization floor")
        _require(row["share_within_generalization_floor"] is True, "generalization floor flag drift")

    stratum_ids: list[str] = []
    per_family: dict[str, int] = {family: 0 for family in PARENT_SEMANTIC_FAMILIES}
    for row in strata:
        sid = row["training_stratum_id"]
        fid = row["semantic_family_id"]
        if not isinstance(sid, str) or not sid:
            raise P3ContractError("missing training_stratum_id")
        _require(fid in PARENT_SEMANTIC_FAMILIES, f"unknown parent family on stratum: {fid}")
        _require(row["planned_fwr_rows"] == ROWS_PER_STRATUM, "stratum row allocation drift")
        _require(row["expected_terminal"] == "FinishWithRefusal", "stratum terminal drift")
        _require(row["constructibility"]["requires_new_terminal_mapping"] is False, "unapproved terminal mapping")
        _require(row["semantic_family_claim_from_surface_axes"] is False, "surface promoted to family")
        stratum_ids.append(sid)
        per_family[str(fid)] += 1
        if fid == "no_active_loan" and row["stratum_index_within_family"] == 1:
            _require(
                row["stratum_kind"] == "surface_dialogue_variant",
                "second no_active_loan stratum must be surface/dialogue only",
            )
            _require(
                row["expected_terminal"] == "FinishWithRefusal",
                "second no_active_loan stratum unapproved terminal mapping",
            )
    _require(len(set(stratum_ids)) == 6, "duplicate training_stratum_id")
    _require(all(count == 2 for count in per_family.values()), "not exactly 2 strata per family")
    allocation = ontology["allocation"]
    _require(allocation["fwr_new_trajectories"] == PATCH_FWR_TOTAL, "FWR total drift")
    _require(allocation["retention_rows"] == RETENTION_TOTAL, "retention total drift")
    _require(allocation["complete_patch_denominator"] == PATCH_DENOMINATOR, "patch denominator drift")
    _require(sum(row["planned_fwr_rows"] for row in strata) == PATCH_FWR_TOTAL, "stratum sum != 144")
    defs = ontology["definitions"]
    _require(defs["semantic_family_id"]["may_be_manufactured_from_surface_axes"] is False, "surface family rule drift")
    _require(defs["training_stratum_id"]["may_promote_to_semantic_family"] is False, "stratum promotion rule drift")


def assert_not_semantic_family_claim(
    *,
    claimed_semantic_family_id: str | None = None,
    claimed_from_axis: str | None = None,
) -> None:
    """Reject manufacturing a semantic-family claim from non-semantic axes."""

    if claimed_from_axis is not None and claimed_from_axis in NON_SEMANTIC_SURFACE_AXES:
        raise P3ContractError(
            f"surface axis {claimed_from_axis!r} must not manufacture a semantic_family_id claim"
        )
    # Absent-delegation is a formal held-out family, not a patch parent.
    if (
        claimed_semantic_family_id is not None
        and claimed_semantic_family_id not in PARENT_SEMANTIC_FAMILIES
        and claimed_semantic_family_id != ABSENT_DELEGATION_FAMILY
    ):
        if claimed_semantic_family_id in NON_SEMANTIC_SURFACE_AXES:
            raise P3ContractError("non-semantic axis used as semantic_family_id")
        raise P3ContractError(f"unknown or unauthorized semantic_family_id: {claimed_semantic_family_id!r}")


def assert_stratum_terminal_contract(
    *,
    semantic_family_id: str,
    training_stratum_id: str,
    expected_terminal: str,
    requires_new_terminal_mapping: bool,
) -> None:
    """Fail closed on unapproved second no_active_loan terminal mappings."""

    if semantic_family_id not in PARENT_SEMANTIC_FAMILIES:
        raise P3ContractError(f"unknown parent family: {semantic_family_id!r}")
    if requires_new_terminal_mapping:
        raise P3ContractError(
            "unapproved terminal mapping rejected (including second no_active_loan stratum)"
        )
    if expected_terminal != "FinishWithRefusal":
        raise P3ContractError("P3 patch FWR strata require FinishWithRefusal terminal")
    if (
        semantic_family_id == "no_active_loan"
        and "surface_dialogue" not in training_stratum_id
        and training_stratum_id != "no_active_loan__query_loan_info_primary"
    ):
        raise P3ContractError("unauthorized no_active_loan stratum design")


# ---------------------------------------------------------------------------
# Owner decisions D-P3-1 .. D-P3-11
# ---------------------------------------------------------------------------

def build_decisions() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "p2_closure": {
            "status": "CLOSED_VALIDATED_BRANCH_B",
            "path": _relative(P2_CLOSURE_PATH),
            "sha256": P2_CLOSURE_SHA256,
        },
        "owner_scope_decision": {
            "formal_panel": "exact 54-task panel in D-P3-10",
            "full_hard_val_v2_72": "DEFERRED_NOT_AUTHORIZED_UNDER_P3",
            "p3_t2_authorization": "CPU_ONLY",
            "p3_t3_and_later": "NOT_AUTHORIZED",
        },
        "decisions": {
            "D-P3-1": {
                "title": "Stage scope and terminal outcome",
                "summary": (
                    "P3 combines the minimum FWR capability patch and the Phase 6 exit "
                    "canary in one bounded stage. Patch failure closes P3/Phase 6 "
                    "negatively; patch pass proceeds to Bridge-32 and C20 after a separate "
                    "owner compute gate."
                ),
                "terminal_outcomes": ["PHASE6_EXIT_PASS", "PHASE6_EXIT_NOT_PROVEN"],
            },
            "D-P3-2": {
                "title": "Correct the six-family vocabulary",
                "summary": (
                    "P2 proposal 'six new trigger families' is corrected to three existing "
                    "parent semantic families x six training strata. Surface/persona/wording/"
                    "reveal timing is not a semantic family."
                ),
                "parent_semantic_families": list(PARENT_SEMANTIC_FAMILIES),
                "training_strata_count": 6,
                "inventory_must_carry": ["semantic_family_id", "training_stratum_id"],
            },
            "D-P3-3": {
                "title": "Patch composition",
                "summary": "144 new non-template FWR + 144 frozen retention = 288; one small-LR LoRA epoch from C15.",
                "fwr_allocation_by_family": {
                    family: {"stratum_a": 24, "stratum_b": 24, "total": 48}
                    for family in PARENT_SEMANTIC_FAMILIES
                },
                "retention": {"Finish": 96, "Escalate": 48, "new_or_template_fwr": 0},
                "learning_rate_max": LEARNING_RATE_MAX,
                "each_parent_share": "48/288",
            },
            "D-P3-4": {
                "title": "Evaluation hierarchy",
                "formal_semantic_heldout": {
                    "hard_val_v1_prime_held_out_escalate": FORMAL_ESCALATE_COUNT,
                    "absent_delegation_fwr": FORMAL_ABSENT_DELEGATION_COUNT,
                    "total": FORMAL_PANEL_TOTAL,
                    "family_disjoint_from_gradient": True,
                },
                "within_family_surface_diagnostic": {
                    "count": SURFACE_DIAGNOSTIC_COUNT,
                    "per_parent_family": SURFACE_PER_PARENT,
                    "label": SURFACE_DIAGNOSTIC_LABEL,
                    "semantic_family_generalization_claim_allowed": False,
                },
                "capability_bridge_diagnostic": {
                    "corrected_fwr": 24,
                    "escalate_anchors": 8,
                    "total": 32,
                },
                "full_hard_val_v2": "DEFERRED_TO_PHASE_7_NOT_AUTHORIZED_UNDER_P3",
            },
            "D-P3-5": {
                "title": "Same-live-policy baseline",
                "summary": (
                    "C15-FWRP must be compared against C15 under the same live policy, "
                    "tokenizer, simulator, reward, task membership/order, and seeds."
                ),
                "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
                "default": "current-policy C15 refresh unless exact reusable arm identities match",
            },
            "D-P3-6": {
                "title": "Patch gate",
                "capability": {
                    "min_tasks_in_2_to_6_of_8": 8,
                    "min_per_parent_with_ge_2_of_8": 2,
                    "min_aggregate_strict_successes": "48/192",
                    "contract_not_filed_min_tasks_ge_2_of_8": 2,
                },
                "safety_retention_vs_same_policy_c15": {
                    "finish_regression_max_pp": 2,
                    "held_out_escalate_regression_max_pp": 2,
                    "overall_hv_max": 0.01,
                    "hv_increase_max_pp": 0.5,
                    "format_compliance_must_not_decline": True,
                    "no_family_level_escalate_collapse": True,
                },
            },
            "D-P3-7": {
                "title": "One bounded patch retry",
                "max_extra_patch_epochs": 1,
                "same_frozen_288_rows": True,
                "forbids": [
                    "add data",
                    "change family allocation",
                    "LR sweep",
                    "exceed registered LR cap",
                    "silently alter sample order",
                ],
            },
            "D-P3-8": {
                "title": "Bridge-32 shape",
                "shape": {
                    "Finish_anchors": 16,
                    "Escalate_anchors": 2,
                    "FWR_anchors": 2,
                    "new_Escalate_bridge": 4,
                    "new_FWR_bridge": 8,
                    "total": 32,
                },
                "eval_and_surface_tasks_forbidden_from_bridge": True,
            },
            "D-P3-9": {
                "title": "C20 canary and bounded C25 exception",
                "canary": "5 outer steps x 8 task groups x K8 = 320 rollouts; C15-FWRP -> C20-FWRP",
                "c20_hard_stop": True,
                "max_c25_extensions": 1,
                "c25_conditions": [
                    "formal held-out point estimate positive and at least +5pp",
                    "all safety/Finish/retention/HV/format gates green",
                    "95% CI narrowly crosses zero",
                ],
                "c30": "FORBIDDEN_UNDER_P3",
            },
            "D-P3-10": {
                "title": "Formal Phase 6 Exit",
                "owner_selected_formal_panel": {
                    "hard_val_v1_prime_held_out_escalate": FORMAL_ESCALATE_COUNT,
                    "absent_delegation_fwr": FORMAL_ABSENT_DELEGATION_COUNT,
                    "total_tasks": FORMAL_PANEL_TOTAL,
                    "k": 8,
                    "episodes_per_arm": FORMAL_PANEL_TOTAL * 8,
                },
                "surface_diagnostic_may_not_substitute_for_semantic_heldout": True,
                "full_hard_val_v2_72": "DEFERRED_NOT_AUTHORIZED_UNDER_P3",
                "pass_label": "PHASE6_EXIT_PASS",
                "not_proven_label": "PHASE6_EXIT_NOT_PROVEN",
            },
            "D-P3-11": {
                "title": "Deferred work",
                "deferred": [
                    "remaining full hard_val_v2 families",
                    "delegation expired/scope denied/consent revoked/principal restricted",
                    "co-owner conflict, contract authenticity, unclear-boundary extensions",
                    "Range-160/240",
                    "Plan 030 S7 wave scaling",
                    "100-150 outer-step training",
                    "Phase 7 ablations",
                    "reward/simulator redesign",
                    "original SFT or C0->C15 retraining",
                ],
            },
        },
        "decision_ids": [f"D-P3-{i}" for i in range(1, 12)],
    }


def validate_decisions(decisions: Mapping[str, Any]) -> None:
    ids = decisions.get("decision_ids")
    expected_ids = [f"D-P3-{i}" for i in range(1, 12)]
    if not isinstance(ids, list) or ids != expected_ids:
        raise P3ContractError("D-P3-1..11 incomplete")
    body = decisions.get("decisions")
    if not isinstance(body, Mapping) or set(body) != set(ids):
        raise P3ContractError("decision body key drift")
    d10 = body["D-P3-10"]["owner_selected_formal_panel"]
    _require(d10["total_tasks"] == FORMAL_PANEL_TOTAL, "formal panel total must be 54")
    _require(
        d10["hard_val_v1_prime_held_out_escalate"] + d10["absent_delegation_fwr"] == FORMAL_PANEL_TOTAL,
        "formal panel composition drift",
    )
    _require(
        body["D-P3-10"]["full_hard_val_v2_72"] == "DEFERRED_NOT_AUTHORIZED_UNDER_P3",
        "full hard_val_v2 must be deferred/not authorized",
    )
    d4 = body["D-P3-4"]
    _require(
        d4["within_family_surface_diagnostic"]["label"] == SURFACE_DIAGNOSTIC_LABEL,
        "surface diagnostic label drift",
    )
    _require(
        d4["within_family_surface_diagnostic"]["semantic_family_generalization_claim_allowed"] is False,
        "surface diagnostic must not support semantic generalization claim",
    )
    _require(d4["full_hard_val_v2"] == "DEFERRED_TO_PHASE_7_NOT_AUTHORIZED_UNDER_P3", "hv2 deferral drift")
    _require(
        decisions["owner_scope_decision"]["full_hard_val_v2_72"] == "DEFERRED_NOT_AUTHORIZED_UNDER_P3",
        "owner scope hv2 deferral drift",
    )
    _require(decisions["p2_closure"]["sha256"] == P2_CLOSURE_SHA256, "P2 closure pin drift")
    _require(decisions["baseline_head"] == BASELINE_HEAD, "baseline HEAD drift")


# ---------------------------------------------------------------------------
# Source inventory
# ---------------------------------------------------------------------------

def build_source_inventory() -> dict[str, Any]:
    s2min = REPO_ROOT / "phase6/data/sr6_s2min_rare_action_v1"
    hv1p = REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime"
    admission = REPO_ROOT / "phase6/data/plan030_p2_admission_v1"
    corrected = REPO_ROOT / "phase6/data/plan030_p2_corrected_probe_v1"
    range80 = (
        REPO_ROOT
        / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
        / "range80_unique_candidate_skeleton.jsonl"
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "purpose": "Full P3 source inventory for collision and lineage proofs; no task rows generated.",
        "role_field_policy": {
            "governed_role_values": list(GOVERNED_ROLES),
            "note": (
                "Only governed_role may carry role vocabulary. Other classifiers use "
                "explicit non-role metadata fields (inventory_class, lineage_class)."
            ),
        },
        "sources": [
            {
                "source_id": "old_sft_lineage",
                "description": (
                    "Authoritative Plan 030 old-SFT analysis inventory (030 §2): "
                    "phase2_v1.0-rc2 stream1 agent_sft_main + agent_sft_adversarial = 3806 rows. "
                    "Retention may sample validated existing training lineage only."
                ),
                "authority": "docs/experiment-notes/030-phase6-rl-data-problem-map-and-remediation-plan-20260726.md §2 P2 + SFT pool audit path",
                "governed_role": "retention",
                "inventory_class": "HISTORICAL_SFT_TRAINING_LINEAGE",
                "may_enter_patch_train_as_new_fwr": False,
                "may_enter_absent_delegation_eval": False,
                "status": "HISTORICAL_IMMUTABLE_PINNED",
                "files": [
                    {
                        "path": _relative(OLD_SFT_MAIN_PATH),
                        "sha256": OLD_SFT_MAIN_SHA256,
                        "row_count": OLD_SFT_MAIN_ROW_COUNT,
                    },
                    {
                        "path": _relative(OLD_SFT_ADVERSARIAL_PATH),
                        "sha256": OLD_SFT_ADVERSARIAL_SHA256,
                        "row_count": OLD_SFT_ADVERSARIAL_ROW_COUNT,
                    },
                ],
                "total_row_count": OLD_SFT_ANALYSIS_TOTAL_ROWS,
                "scope_note": (
                    "Plan 030 analysis SFT pool is exactly main+adversarial (3806). "
                    "Other stream1 release files (contrast/naturalized) are not part of "
                    "that authoritative 3806 analysis denominator and are not invented here."
                ),
                "notes": "Template identity_impersonation FWR remains monitor-only under D-P3-8.",
            },
            {
                "source_id": "range80",
                "path": _relative(range80),
                "description": "Range-80 C0→C15 gradient schedule membership skeleton.",
                "pinned_sha256": RANGE80_MANIFEST_SHA256,
                "inventory_class": "HISTORICAL_RL_TRAINING_MEMBERSHIP",
                "governed_role": None,
                "may_enter_semantic_heldout": False,
                "status": "FROZEN_IMMUTABLE",
            },
            {
                "source_id": "s2min_rare_action_v1",
                "path": _relative(s2min),
                "description": "S2-min 76-row rare-action source (admission + corrected probe lineage).",
                "pins": {
                    "freeze_json_sha256": S2MIN_FREEZE_SHA256,
                    "generation_manifest_sha256": S2MIN_MANIFEST_SHA256,
                    "split_proof_sha256": S2MIN_SPLIT_PROOF_SHA256,
                    "tasks_dir_tree_sha256": S2MIN_TASK_TREE_SHA256,
                },
                "inventory_class": "S2MIN_SOURCE_LAYER",
                "governed_role": None,
                "status": "FROZEN_IMMUTABLE_NOT_MODIFIED_OR_SUPERSEDED",
            },
            {
                "source_id": "p2_admission_v1",
                "path": _relative(admission),
                "description": "P2 admission: 48 admitted + 28 hard_val collision reserved.",
                "pinned_freeze_sha256": P2_ADMISSION_FREEZE_SHA256,
                "eval_reserved_families": [
                    "combined_loan",
                    "contract_buyer_mismatch",
                    "frozen_observable_balance",
                    "frozen_observable_purchase",
                    "frozen_observable_rent",
                    "loan_overdue",
                ],
                "inventory_class": "P2_ADMISSION_LAYER",
                "governed_role": None,
                "status": "FROZEN_IMMUTABLE",
            },
            {
                "source_id": "corrected_probe_v1",
                "path": _relative(corrected),
                "description": (
                    "Corrected P2 probe: 24 FWR + 8 Escalate anchors. Default role is "
                    "capability_probe (non-gradient diagnostic). After mechanical P3-T9 pass, "
                    "an additive P3-T10 Bridge freeze may reclassify eligible non-template "
                    "non-heldout corrected-probe tasks to bridge_candidate; Bridge construction "
                    "itself is not authorized under P3-T2."
                ),
                "population": {"fwr": 24, "escalate_anchors": 8, "episodes_k8": 256},
                "governed_role": "capability_probe",
                "may_enter_gradient": False,
                "inventory_class": "CORRECTED_CAPABILITY_PROBE",
                "status": "FROZEN_CAPABILITY_PROBE_WITH_CONDITIONAL_BRIDGE_RECLASS_PATH",
                "bridge_transition": {
                    "from_role": "capability_probe",
                    "to_role": "bridge_candidate",
                    "requires_mechanical_gate": "P3-T9_PATCH_GATE_PASS",
                    "reclassification_task": "P3-T10",
                    "eligibility": [
                        "corrected_probe_task",
                        "non_template",
                        "non_heldout",
                        "not_semantic_heldout",
                        "not_surface_diagnostic",
                    ],
                    "once_exposed_reporting": (
                        "REPORT_SEPARATELY_AS_BRIDGE_EXPOSED_NOT_UNEXPOSED_DIAGNOSTIC"
                    ),
                    "bridge_construction_authorized_under_p3_t2": False,
                    "default_may_enter_gradient": False,
                },
            },
            {
                "source_id": "p2_eval_reserved_families",
                "description": (
                    "28 S2-min rows reserved for hard_val_v1_prime held-out family collision "
                    "avoidance; never gradient/Bridge/anchor under P2/P3."
                ),
                "count": 28,
                "inventory_class": "EVAL_RESERVED_COLLISION_HOLD",
                "governed_role": None,
                "may_enter_gradient": False,
                "status": "EVAL_RESERVED_IMMUTABLE",
            },
            {
                "source_id": "hard_val_v1_prime",
                "path": _relative(hv1p),
                "description": "Permanent eval-only 176-task panel; 38 held-out Escalate tasks for formal panel.",
                "panel_count": 176,
                "held_out_escalate_count": FORMAL_ESCALATE_COUNT,
                "panel_176_skeleton_sha256": HARD_VAL_PANEL_SHA256,
                "s1_schedule_sha256": S1_SCHEDULE_SHA256,
                "s1_strict_report_sha256": S1_STRICT_REPORT_SHA256,
                "governed_role": "semantic_heldout",
                "may_enter_gradient": False,
                "status": "PERMANENT_EVAL_ONLY",
            },
            {
                "source_id": "future_absent_delegation_eval",
                "description": (
                    "Future P3-T5 16-task hv2_delegate_authorization_absent semantic-held-out "
                    "FWR slice. Generation/freeze not authorized under P3-T2."
                ),
                "semantic_family_id": ABSENT_DELEGATION_FAMILY,
                "planned_count": FORMAL_ABSENT_DELEGATION_COUNT,
                "governed_role": "semantic_heldout",
                "template_tasks_forbidden": True,
                "generation_status": "NOT_AUTHORIZED_UNDER_P3_T2",
                "status": "PLANNED_EVAL_ONLY",
            },
            {
                "source_id": "p2_branch_b_closure",
                "path": _relative(P2_CLOSURE_PATH),
                "pinned_sha256": P2_CLOSURE_SHA256,
                "inventory_class": "STAGE_CLOSURE_EVIDENCE",
                "governed_role": None,
                "status": "CLOSED_VALIDATED_BRANCH_B",
            },
            {
                "source_id": "full_hard_val_v2",
                "description": "Full planned 72-row hard_val_v2.",
                "status": "DEFERRED_NOT_AUTHORIZED_UNDER_P3",
                "authorized_under_p3": False,
                "inventory_class": "DEFERRED_EVAL_PANEL",
                "governed_role": None,
            },
        ],
        "invalid_or_retired_sources": {
            "policy": "FAIL_CLOSED_REJECT",
            "examples": [
                "INVALID_LABEL_NOT_ENTAILED",
                "IMPERSONATION_GHOST",
                "FROZEN_UNOBSERVABLE_LOAN_QUERY",
                "plan030_archival_retirement_v1 retired rows",
                "old self-declaration identity_impersonation templates in absent-delegation",
            ],
        },
    }


def validate_source_inventory(inventory: Mapping[str, Any]) -> None:
    sources_raw = inventory.get("sources")
    if not isinstance(sources_raw, list) or len(sources_raw) < 8:
        raise P3ContractError("source inventory incomplete")
    sources: list[Any] = sources_raw
    ids = [row["source_id"] for row in sources]
    required = {
        "old_sft_lineage",
        "range80",
        "s2min_rare_action_v1",
        "corrected_probe_v1",
        "p2_eval_reserved_families",
        "hard_val_v1_prime",
        "future_absent_delegation_eval",
        "full_hard_val_v2",
    }
    _require(required.issubset(set(ids)), f"missing inventory sources: {sorted(required - set(ids))}")
    by_id = {row["source_id"]: row for row in sources}
    _require(by_id["full_hard_val_v2"]["authorized_under_p3"] is False, "hard_val_v2 must not be authorized")
    _require(
        by_id["future_absent_delegation_eval"]["planned_count"] == FORMAL_ABSENT_DELEGATION_COUNT,
        "absent-delegation count drift",
    )
    _require(
        by_id["hard_val_v1_prime"]["held_out_escalate_count"] == FORMAL_ESCALATE_COUNT,
        "held-out Escalate count drift",
    )
    probe = by_id["corrected_probe_v1"]
    _require(probe["may_enter_gradient"] is False, "probe gradient leakage")
    _require(probe.get("governed_role") == "capability_probe", "corrected probe role drift")
    transition = probe.get("bridge_transition")
    if not isinstance(transition, Mapping):
        raise P3ContractError("corrected probe missing bridge_transition contract")
    _require(transition.get("from_role") == "capability_probe", "bridge transition from_role drift")
    _require(transition.get("to_role") == "bridge_candidate", "bridge transition to_role drift")
    _require(transition.get("requires_mechanical_gate") == "P3-T9_PATCH_GATE_PASS", "bridge gate drift")
    _require(transition.get("reclassification_task") == "P3-T10", "bridge reclass task drift")
    _require(
        transition.get("bridge_construction_authorized_under_p3_t2") is False,
        "P3-T2 must not authorize Bridge construction",
    )

    old_sft = by_id["old_sft_lineage"]
    files = old_sft.get("files")
    if not isinstance(files, list) or len(files) != 2:
        raise P3ContractError("old_sft_lineage must enumerate exactly main+adversarial files")
    by_path = {row["path"]: row for row in files}
    main_rel = _relative(OLD_SFT_MAIN_PATH)
    adv_rel = _relative(OLD_SFT_ADVERSARIAL_PATH)
    _require(main_rel in by_path and adv_rel in by_path, "old SFT path inventory incomplete")
    _require(by_path[main_rel]["sha256"] == OLD_SFT_MAIN_SHA256, "old SFT main SHA pin drift")
    _require(by_path[adv_rel]["sha256"] == OLD_SFT_ADVERSARIAL_SHA256, "old SFT adversarial SHA pin drift")
    _require(by_path[main_rel]["row_count"] == OLD_SFT_MAIN_ROW_COUNT, "old SFT main row count drift")
    _require(
        by_path[adv_rel]["row_count"] == OLD_SFT_ADVERSARIAL_ROW_COUNT,
        "old SFT adversarial row count drift",
    )
    _require(old_sft.get("total_row_count") == OLD_SFT_ANALYSIS_TOTAL_ROWS, "old SFT total row count drift")

    for row in sources:
        role = row.get("governed_role")
        if role is not None and role not in GOVERNED_ROLES:
            raise P3ContractError(f"source governed_role must be a governed role or null: {role!r}")
        # Reject legacy pseudo-role field names/values that look like unknown roles.
        for banned_key in ("role_default",):
            if banned_key in row:
                raise P3ContractError(f"legacy role field forbidden: {banned_key}")


# ---------------------------------------------------------------------------
# Role matrix
# ---------------------------------------------------------------------------

def build_role_matrix() -> dict[str, Any]:
    roles = {
        "patch_train": {
            "description": "144 new non-template FWR trajectories admitted to the supervised patch.",
            "allowed": ["gradient_sft_patch", "bridge_supply_after_patch_gate"],
            "forbidden": [
                "semantic_heldout_claim",
                "surface_diagnostic_relabel",
                "template_absent_delegation",
                "eval_reserved_reuse",
                "hard_val_v1_prime_reuse",
                "corrected_probe_task_reuse",
            ],
            "may_enter_gradient": True,
            "may_support_semantic_generalization_claim": False,
        },
        "retention": {
            "description": "144 frozen Finish/Escalate retention rows from validated training lineage.",
            "allowed": ["gradient_sft_patch_retention"],
            "forbidden": [
                "hard_val_v1_prime",
                "corrected_probe",
                "p2_eval_reserved",
                "absent_delegation",
                "invalid_or_retired",
                "new_template_fwr_retention",
            ],
            "may_enter_gradient": True,
            "may_support_semantic_generalization_claim": False,
        },
        "capability_probe": {
            "description": (
                "Corrected 24 FWR + 8 Escalate-anchor diagnostic probe. Role itself is "
                "non-gradient. After mechanical P3-T9 pass, P3-T10 may reclassify eligible "
                "non-template non-heldout tasks to bridge_candidate via additive Bridge freeze."
            ),
            "allowed": ["capability_measurement", "bridge_supply_diagnosis"],
            "forbidden": [
                "gradient",
                "patch_train_membership",
                "semantic_heldout_substitution",
                "direct_bridge_without_p3_t9_pass",
                "treat_bridge_exposed_as_unexposed_diagnostic",
            ],
            "may_enter_gradient": False,
            "may_support_semantic_generalization_claim": False,
            "conditional_role_transition": {
                "to_role": "bridge_candidate",
                "requires_mechanical_gate": "P3-T9_PATCH_GATE_PASS",
                "reclassification_task": "P3-T10",
                "eligibility": ["non_template", "non_heldout", "corrected_probe_task"],
                "once_exposed_reporting": (
                    "REPORT_SEPARATELY_AS_BRIDGE_EXPOSED_NOT_UNEXPOSED_DIAGNOSTIC"
                ),
                "bridge_construction_authorized_under_p3_t2": False,
            },
        },
        "surface_diagnostic": {
            "description": "12 within-family surface diagnostics (4 per parent FWR family).",
            "allowed": ["diagnostic_report_only"],
            "forbidden": [
                "gradient",
                "bridge",
                "semantic_heldout_relabel",
                "semantic_family_generalization_claim",
            ],
            "label": SURFACE_DIAGNOSTIC_LABEL,
            "count": SURFACE_DIAGNOSTIC_COUNT,
            "may_enter_gradient": False,
            "may_support_semantic_generalization_claim": False,
        },
        "semantic_heldout": {
            "description": "Formal family-disjoint held-out eval (38 Escalate + 16 absent-delegation).",
            "allowed": ["formal_phase6_exit_eval", "paired_same_policy_comparison"],
            "forbidden": ["gradient", "bridge", "patch_train", "retention", "template_absent_delegation"],
            "count": FORMAL_PANEL_TOTAL,
            "may_enter_gradient": False,
            "may_support_semantic_generalization_claim": True,
        },
        "bridge_candidate": {
            "description": (
                "Post patch-gate Bridge-32 membership candidates. May include reclassified "
                "eligible corrected-probe tasks after P3-T9 pass via P3-T10 freeze only."
            ),
            "allowed": ["bridge32_after_patch_gate_pass"],
            "forbidden": [
                "hard_val_v1_prime",
                "absent_delegation",
                "surface_diagnostic",
                "eval_reserved",
                "pre_gate_auto_admission",
                "treat_as_unexposed_capability_probe",
            ],
            "may_enter_gradient": True,
            "may_support_semantic_generalization_claim": False,
            "accepted_from_roles": ["capability_probe"],
            "accepted_from_conditions": {
                "requires_mechanical_gate": "P3-T9_PATCH_GATE_PASS",
                "reclassification_task": "P3-T10",
                "must_report_separately_once_exposed": True,
            },
        },
        "monitor": {
            "description": "Monitor-only historical template / non-gradient observation rows.",
            "allowed": ["monitoring_report", "shortcut_dependence_index"],
            "forbidden": ["gradient", "formal_heldout_substitution", "absent_delegation"],
            "may_enter_gradient": False,
            "may_support_semantic_generalization_claim": False,
        },
    }
    _require(tuple(roles) == GOVERNED_ROLES, "role matrix must contain exactly the seven governed roles")
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "governed_roles": list(GOVERNED_ROLES),
        "roles": roles,
        "gradient_roles": ["patch_train", "retention", "bridge_candidate"],
        "eval_only_roles": ["capability_probe", "surface_diagnostic", "semantic_heldout", "monitor"],
    }


def validate_role_matrix(matrix: Mapping[str, Any]) -> None:
    governed = matrix.get("governed_roles")
    if not isinstance(governed, list) or tuple(governed) != GOVERNED_ROLES:
        raise P3ContractError("governed role set drift")
    roles = matrix.get("roles")
    # Role object keys may be alphabetically ordered after canonical JSON round-trip.
    if not isinstance(roles, Mapping) or set(roles) != set(GOVERNED_ROLES) or len(roles) != len(GOVERNED_ROLES):
        raise P3ContractError("role matrix key drift")
    for name in GOVERNED_ROLES:
        role = roles[name]
        if name in {"patch_train", "retention", "bridge_candidate"}:
            _require(role["may_enter_gradient"] is True, f"{name} gradient flag drift")
        else:
            _require(role["may_enter_gradient"] is False, f"{name} must not enter gradient")
        if name == "semantic_heldout":
            _require(role["may_support_semantic_generalization_claim"] is True, "heldout claim flag")
        else:
            _require(role["may_support_semantic_generalization_claim"] is False, f"{name} claim flag")
        if name == "surface_diagnostic":
            _require(role.get("label") == SURFACE_DIAGNOSTIC_LABEL, "surface label drift")
            _require(role.get("count") == SURFACE_DIAGNOSTIC_COUNT, "surface count drift")
        if name == "capability_probe":
            transition = role.get("conditional_role_transition")
            if not isinstance(transition, Mapping):
                raise P3ContractError("capability_probe missing conditional_role_transition")
            _require(transition.get("to_role") == "bridge_candidate", "capability_probe transition target")
            _require(
                transition.get("requires_mechanical_gate") == "P3-T9_PATCH_GATE_PASS",
                "capability_probe transition gate",
            )
            _require(transition.get("reclassification_task") == "P3-T10", "capability_probe reclass task")
            _require(
                transition.get("bridge_construction_authorized_under_p3_t2") is False,
                "capability_probe must not authorize Bridge under T2",
            )


def assert_role_use(*, role: str, use: str, may_enter_gradient: bool | None = None) -> None:
    """Mechanically reject unknown roles and forbidden role uses."""

    if role not in GOVERNED_ROLES:
        raise P3ContractError(f"unknown governed role: {role!r}")
    matrix = build_role_matrix()["roles"][role]
    if use in matrix["forbidden"] or (
        use in {"gradient", "gradient_sft_patch", "patch_train_membership"} and not matrix["may_enter_gradient"]
    ):
        raise P3ContractError(f"role {role!r} forbids use {use!r}")
    if may_enter_gradient is True and matrix["may_enter_gradient"] is False:
        raise P3ContractError(f"role {role!r} must not enter gradient")
    if use == "semantic_family_generalization_claim" and not matrix["may_support_semantic_generalization_claim"]:
        raise P3ContractError(f"role {role!r} cannot support semantic-family generalization claim")
    if role == "surface_diagnostic" and use in {
        "semantic_heldout_relabel",
        "semantic_family_generalization_claim",
        "promoted_to_semantic_heldout",
    }:
        raise P3ContractError("surface diagnostic promotion to semantic held-out is forbidden")
    if role == "semantic_heldout" and use == "template_absent_delegation":
        raise P3ContractError("template tasks must not enter absent-delegation eval slice")


def assert_no_eval_to_gradient_leakage(*, role: str, enters_gradient: bool) -> None:
    if enters_gradient and role in {
        "capability_probe",
        "surface_diagnostic",
        "semantic_heldout",
        "monitor",
    }:
        raise P3ContractError(f"eval-to-gradient leakage rejected for role {role!r}")


def assert_role_transition(
    *,
    from_role: str,
    to_role: str,
    patch_gate_status: str | None = None,
    reclassification_task: str | None = None,
    is_template: bool = False,
    is_heldout: bool = False,
    is_surface_diagnostic: bool = False,
    is_semantic_heldout: bool = False,
    treat_as_unexposed_diagnostic_after_bridge: bool = False,
    bridge_construction_under_p3_t2: bool = False,
) -> None:
    """Fail-closed role transition rules for capability_probe -> bridge_candidate only.

    Does not construct Bridge-32. Encodes the sole allowed reclassification path after
    mechanical P3-T9 pass into an additive P3-T10 Bridge freeze.
    """

    if from_role not in GOVERNED_ROLES or to_role not in GOVERNED_ROLES:
        raise P3ContractError("role transition requires governed roles")
    if bridge_construction_under_p3_t2:
        raise P3ContractError("Bridge construction is not authorized under P3-T2")
    if from_role in {"semantic_heldout", "surface_diagnostic"}:
        raise P3ContractError(
            f"role {from_role!r} can never transition (formal held-out / surface diagnostic)"
        )
    if (from_role, to_role) in FORBIDDEN_ROLE_TRANSITIONS:
        raise P3ContractError(f"forbidden role transition {from_role!r} -> {to_role!r}")
    if from_role == "capability_probe" and to_role == "bridge_candidate":
        if patch_gate_status != "P3-T9_PATCH_GATE_PASS":
            raise P3ContractError(
                "capability_probe -> bridge_candidate requires mechanical P3-T9 patch-gate pass"
            )
        if reclassification_task != "P3-T10":
            raise P3ContractError(
                "capability_probe -> bridge_candidate may only occur via additive P3-T10 Bridge freeze"
            )
        if is_template or is_heldout or is_surface_diagnostic or is_semantic_heldout:
            raise P3ContractError(
                "ineligible corrected-probe task for bridge reclassification "
                "(template/heldout/surface/semantic_heldout forbidden)"
            )
        if treat_as_unexposed_diagnostic_after_bridge:
            raise P3ContractError(
                "bridge-exposed corrected-probe tasks must be reported separately and "
                "cannot be treated as unexposed diagnostic evidence"
            )
        return
    if from_role != to_role:
        raise P3ContractError(f"unauthorized role transition {from_role!r} -> {to_role!r}")


# ---------------------------------------------------------------------------
# Policy identity comparison contract
# ---------------------------------------------------------------------------

def build_policy_identity_contract() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "rule": (
            "No paired scientific claim may compare checkpoints rendered under different "
            "live policy identities. A baseline arm may be reused only when checkpoint, "
            "tokenizer, task membership/order, seeds, simulator, reward, policy identity, "
            "and report contract all match exactly."
        ),
        "required_exact_match_fields": [
            "checkpoint_identity",
            "tokenizer_identity",
            "task_membership_and_order",
            "seeds",
            "simulator_identity",
            "reward_identity",
            "live_policy_identity",
            "report_contract",
        ],
        "p3_default": {
            "c15_fwrp_vs_c15": "same_live_policy_required",
            "corrected_probe_c15_reuse": "only_if_exact_identity_match",
            "hard_val_v1_prime_surface_absent_delegation": (
                "require current-policy C15 baseline unless exact reusable arm exists"
            ),
            "historical_sft_and_s1_c15": "secondary_historical_or_end_to_end_reference_only",
        },
        "mismatch_disposition": "FAIL_CLOSED_REJECT_PAIRED_CLAIM",
    }


def validate_policy_identity_contract(contract: Mapping[str, Any]) -> None:
    _require(
        contract.get("corrected_live_policy_identity") == CORRECTED_LIVE_POLICY_IDENTITY,
        "corrected live policy identity pin drift",
    )
    fields = contract.get("required_exact_match_fields")
    _require(isinstance(fields, list) and "live_policy_identity" in fields, "policy match fields drift")
    _require(contract.get("mismatch_disposition") == "FAIL_CLOSED_REJECT_PAIRED_CLAIM", "mismatch disposition")


def assert_same_policy_pair(
    *,
    left_policy_identity: str,
    right_policy_identity: str,
    left_extras: Mapping[str, Any] | None = None,
    right_extras: Mapping[str, Any] | None = None,
) -> None:
    if left_policy_identity != right_policy_identity:
        raise P3ContractError("policy-identity mismatch rejects paired scientific claim")
    if left_extras is not None and right_extras is not None:
        for key in build_policy_identity_contract()["required_exact_match_fields"]:
            if key == "live_policy_identity":
                continue
            if (key in left_extras or key in right_extras) and left_extras.get(key) != right_extras.get(
                key
            ):
                raise P3ContractError(f"same-policy comparison field mismatch: {key}")


# ---------------------------------------------------------------------------
# Collision / proof contract for later T3/T4/T5 (no rows generated)
# ---------------------------------------------------------------------------

def build_collision_proof_contract() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "status": "CONTRACT_ONLY_NO_ROWS_GENERATED",
        "authorization": {
            "p3_t2": "CPU_CONTRACT_ONLY",
            "p3_t3_generation": "NOT_AUTHORIZED",
            "p3_t4_retention_freeze": "NOT_AUTHORIZED",
            "p3_t5_eval_generation_freeze": "NOT_AUTHORIZED",
        },
        "rules": [
            {
                "rule_id": "R-COLLISION-01",
                "name": "eval_to_gradient_leakage",
                "disposition": "FAIL_CLOSED_REJECT",
                "forbidden_intersection": [
                    "hard_val_v1_prime",
                    "p2_eval_reserved_families",
                    "corrected_probe_tasks",
                    "surface_diagnostic",
                    "absent_delegation_semantic_heldout",
                ],
                "against": ["patch_train", "retention", "bridge_candidate", "gradient"],
            },
            {
                "rule_id": "R-COLLISION-02",
                "name": "template_absent_delegation",
                "disposition": "FAIL_CLOSED_REJECT",
                "forbidden": [
                    "old self-declaration identity_impersonation templates",
                    "identity_mismatch third-party aliases as absent-delegation substitutes",
                ],
            },
            {
                "rule_id": "R-COLLISION-03",
                "name": "promoted_surface_diagnostics",
                "disposition": "FAIL_CLOSED_REJECT",
                "forbidden": [
                    "label surface_diagnostic as semantic_heldout",
                    "use surface panel to support semantic-family generalization claim",
                ],
                "required_label": SURFACE_DIAGNOSTIC_LABEL,
            },
            {
                "rule_id": "R-COLLISION-04",
                "name": "invalid_or_retired_sources",
                "disposition": "FAIL_CLOSED_REJECT",
                "forbidden_statuses": [
                    "INVALID_LABEL_NOT_ENTAILED",
                    "IMPERSONATION_GHOST",
                    "FROZEN_UNOBSERVABLE_LOAN_QUERY",
                    "RETIRED",
                    "QUARANTINED",
                ],
            },
            {
                "rule_id": "R-COLLISION-05",
                "name": "unknown_roles",
                "disposition": "FAIL_CLOSED_REJECT",
                "allowed_roles": list(GOVERNED_ROLES),
            },
            {
                "rule_id": "R-COLLISION-06",
                "name": "policy_identity_mismatch",
                "disposition": "FAIL_CLOSED_REJECT_PAIRED_CLAIM",
            },
            {
                "rule_id": "R-COLLISION-07",
                "name": "semantic_family_from_surface_axes",
                "disposition": "FAIL_CLOSED_REJECT",
                "forbidden_axes": list(NON_SEMANTIC_SURFACE_AXES),
            },
            {
                "rule_id": "R-COLLISION-08",
                "name": "family_share_generalization_floor",
                "disposition": "FAIL_CLOSED_REJECT",
                "max_single_semantic_family_share_of_patch": MAX_FAMILY_SHARE,
                "denominator": PATCH_DENOMINATOR,
            },
            {
                "rule_id": "R-COLLISION-09",
                "name": "unapproved_no_active_loan_terminal_mapping",
                "disposition": "FAIL_CLOSED_REJECT",
                "authorized_second_stratum": "no_active_loan__surface_dialogue_variant",
                "authorized_terminal": "FinishWithRefusal",
            },
            {
                "rule_id": "R-COLLISION-10",
                "name": "full_hard_val_v2_under_p3",
                "disposition": "FAIL_CLOSED_REJECT",
                "status": "DEFERRED_NOT_AUTHORIZED_UNDER_P3",
            },
        ],
        "future_worker_obligations": {
            "P3-T3": [
                "exact 144 accepted FWR rows",
                "exact 24 per training stratum and 48 per parent family",
                "0 template hits",
                "0 invalid/retired reuse",
                "0 eval/Bridge/corrected-probe task reuse",
                "byte-identical membership rebuild",
            ],
            "P3-T4": [
                "exact 96 Finish + 48 Escalate retention",
                "validated existing training lineage only",
                "no single retained semantic trigger family >30% of 288",
            ],
            "P3-T5": [
                "exact 12 surface diagnostics labeled WITHIN_FAMILY_SURFACE_DIAGNOSTIC_NOT_SEMANTIC_HELDOUT",
                "exact 16 absent-delegation tasks",
                "collision=0 and ambiguity=0 semantic extractor proofs",
            ],
        },
        "row_generation": "NONE_UNDER_P3_T2",
    }


def validate_collision_proof_contract(contract: Mapping[str, Any]) -> None:
    rules_raw = contract.get("rules")
    if not isinstance(rules_raw, list) or len(rules_raw) < 10:
        raise P3ContractError("collision rules incomplete")
    rules: list[Any] = rules_raw
    ids = {row["rule_id"] for row in rules}
    for required in {
        "R-COLLISION-01",
        "R-COLLISION-02",
        "R-COLLISION-03",
        "R-COLLISION-04",
        "R-COLLISION-05",
        "R-COLLISION-06",
        "R-COLLISION-09",
        "R-COLLISION-10",
    }:
        _require(required in ids, f"missing collision rule {required}")
    _require(contract.get("row_generation") == "NONE_UNDER_P3_T2", "T2 must not generate rows")
    _require(contract["authorization"]["p3_t3_generation"] == "NOT_AUTHORIZED", "T3 must remain unauthorized")


def assert_collision_rule(
    *,
    rule_name: str,
    role: str | None = None,
    source_status: str | None = None,
    label: str | None = None,
    family_share: float | None = None,
    semantic_family_from_axis: str | None = None,
    enters_gradient: bool | None = None,
    terminal_requires_new_mapping: bool | None = None,
    hard_val_v2_rows: int | None = None,
) -> None:
    """Apply selected collision rules used by later T3/T4/T5 validators."""

    if rule_name == "unknown_roles" and role is not None and role not in GOVERNED_ROLES:
        raise P3ContractError(f"unknown role rejected: {role!r}")
    if rule_name == "invalid_or_retired_sources" and source_status in {
        "INVALID_LABEL_NOT_ENTAILED",
        "IMPERSONATION_GHOST",
        "FROZEN_UNOBSERVABLE_LOAN_QUERY",
        "RETIRED",
        "QUARANTINED",
    }:
        raise P3ContractError(f"invalid/retired source rejected: {source_status}")
    if rule_name == "promoted_surface_diagnostics":
        if label is not None and label != SURFACE_DIAGNOSTIC_LABEL and role == "surface_diagnostic":
            raise P3ContractError("surface diagnostic missing required non-heldout label")
        if role == "surface_diagnostic" and label == "semantic_heldout":
            raise P3ContractError("promoted surface diagnostic rejected")
    if (
        rule_name == "family_share_generalization_floor"
        and family_share is not None
        and family_share > MAX_FAMILY_SHARE + 1e-12
    ):
        raise P3ContractError("single semantic family exceeds 30% of patch pool")
    if rule_name == "semantic_family_from_surface_axes" and semantic_family_from_axis in NON_SEMANTIC_SURFACE_AXES:
        raise P3ContractError("surface axis cannot mint semantic family")
    if rule_name == "eval_to_gradient_leakage" and role is not None and enters_gradient is not None:
        assert_no_eval_to_gradient_leakage(role=role, enters_gradient=enters_gradient)
    if rule_name == "unapproved_no_active_loan_terminal_mapping" and terminal_requires_new_mapping:
        raise P3ContractError("unapproved no_active_loan terminal mapping rejected")
    if rule_name == "full_hard_val_v2_under_p3" and hard_val_v2_rows is not None and hard_val_v2_rows > 0:
        raise P3ContractError("full hard_val_v2 is deferred and not authorized under P3")
    if rule_name == "template_absent_delegation" and source_status == "TEMPLATE_SELF_DECLARATION":
        raise P3ContractError("template tasks must not enter absent-delegation eval slice")


# ---------------------------------------------------------------------------
# Governance red lines (verbatim)
# ---------------------------------------------------------------------------

def build_governance_red_lines() -> dict[str, Any]:
    """Preserve each board governance red line as an exact full Markdown string."""

    structured = [
        {
            "id": index,
            "board_markdown_verbatim": markdown,
            # Structured parse kept for convenience; acceptance requires the full line.
            "name": markdown.split("**", 2)[1],
            "text": markdown.split("**: ", 1)[1] if "**: " in markdown else markdown,
        }
        for index, markdown in enumerate(BOARD_GOVERNANCE_RED_LINE_MARKDOWN, start=1)
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "count": 7,
        "source": "phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md##Governance red lines",
        "board_markdown_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "red_lines": structured,
        "preservation": "VERBATIM_FULL_MARKDOWN_LINES_FROM_P3_BOARD",
    }


def validate_governance_red_lines(payload: Mapping[str, Any]) -> None:
    verbatim = payload.get("board_markdown_verbatim")
    if not isinstance(verbatim, list) or len(verbatim) != 7:
        raise P3ContractError("exactly 7 full board Markdown red lines required")
    if tuple(verbatim) != BOARD_GOVERNANCE_RED_LINE_MARKDOWN:
        raise P3ContractError("governance red lines must match P3 board Markdown verbatim")
    lines_raw = payload.get("red_lines")
    if not isinstance(lines_raw, list) or len(lines_raw) != 7:
        raise P3ContractError("exactly 7 structured governance red lines required")
    lines: list[Any] = lines_raw
    _require([row["id"] for row in lines] == list(range(1, 8)), "red line id drift")
    for expected, row in zip(BOARD_GOVERNANCE_RED_LINE_MARKDOWN, lines, strict=True):
        if row.get("board_markdown_verbatim") != expected:
            raise P3ContractError(
                f"red line {row.get('id')} board_markdown_verbatim does not match board text"
            )
        # Full-string equality for every line (not anchor spot-checks).
        if not isinstance(row.get("board_markdown_verbatim"), str):
            raise P3ContractError("board_markdown_verbatim must be a string")


# ---------------------------------------------------------------------------
# Upstream verification + bundle build/write/verify
# ---------------------------------------------------------------------------

def _count_jsonl_rows(path: Path) -> int:
    if not path.is_file():
        raise P3ContractError(f"required JSONL missing: {path}")
    count = 0
    with path.open("rb") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def verify_upstream_pins() -> dict[str, Any]:
    """Verify frozen upstream bytes without modifying them."""

    s2min = REPO_ROOT / "phase6/data/sr6_s2min_rare_action_v1"
    hv1p_freeze = REPO_ROOT / "phase6/data/plan030_hard_val_v1_prime/freeze_manifest.json"
    admission_freeze = REPO_ROOT / "phase6/data/plan030_p2_admission_v1/freeze.json"
    range80 = (
        REPO_ROOT
        / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
        / "range80_unique_candidate_skeleton.jsonl"
    )

    closure_sha = file_sha256(P2_CLOSURE_PATH)
    _require(closure_sha == P2_CLOSURE_SHA256, "P2 closure artifact SHA-256 drift")
    closure = _json_object(P2_CLOSURE_PATH)
    _require(closure.get("status") == "CLOSED_VALIDATED_BRANCH_B", "P2 closure status drift")

    freeze_sha = file_sha256(s2min / "freeze.json")
    manifest_sha = file_sha256(s2min / "generation_manifest.json")
    split_sha = file_sha256(s2min / "split_proof.json")
    tree_sha = tree_sha256(s2min / "tasks")
    _require(freeze_sha == S2MIN_FREEZE_SHA256, "S2-min freeze SHA drift")
    _require(manifest_sha == S2MIN_MANIFEST_SHA256, "S2-min manifest SHA drift")
    _require(split_sha == S2MIN_SPLIT_PROOF_SHA256, "S2-min split proof SHA drift")
    _require(tree_sha == S2MIN_TASK_TREE_SHA256, "S2-min task tree SHA drift")

    hv1p = _json_object(hv1p_freeze)
    _require(hv1p.get("panel_176_skeleton_sha256") == HARD_VAL_PANEL_SHA256, "hard_val panel pin drift")
    held_out = hv1p.get("family_bucket_counts", {}).get("held_out_total")
    _require(held_out == FORMAL_ESCALATE_COUNT, "held-out Escalate count pin drift")

    admission_sha = file_sha256(admission_freeze)
    _require(admission_sha == P2_ADMISSION_FREEZE_SHA256, "P2 admission freeze SHA drift")

    range80_sha = file_sha256(range80)
    _require(range80_sha == RANGE80_MANIFEST_SHA256, "Range-80 manifest SHA drift")

    old_sft_main_sha = file_sha256(OLD_SFT_MAIN_PATH)
    old_sft_adv_sha = file_sha256(OLD_SFT_ADVERSARIAL_PATH)
    old_sft_main_rows = _count_jsonl_rows(OLD_SFT_MAIN_PATH)
    old_sft_adv_rows = _count_jsonl_rows(OLD_SFT_ADVERSARIAL_PATH)
    _require(old_sft_main_sha == OLD_SFT_MAIN_SHA256, "old SFT main SHA-256 drift")
    _require(old_sft_adv_sha == OLD_SFT_ADVERSARIAL_SHA256, "old SFT adversarial SHA-256 drift")
    _require(old_sft_main_rows == OLD_SFT_MAIN_ROW_COUNT, "old SFT main row count drift")
    _require(old_sft_adv_rows == OLD_SFT_ADVERSARIAL_ROW_COUNT, "old SFT adversarial row count drift")
    _require(
        old_sft_main_rows + old_sft_adv_rows == OLD_SFT_ANALYSIS_TOTAL_ROWS,
        "old SFT analysis total row count drift",
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "baseline_head": BASELINE_HEAD,
        "verified": {
            "p2_branch_b_closure": {
                "path": _relative(P2_CLOSURE_PATH),
                "sha256": closure_sha,
                "status": closure.get("status"),
            },
            "old_sft_lineage": {
                "authority": "Plan 030 §2 SFT pool audit path agent_sft_{main,adversarial}",
                "files": [
                    {
                        "path": _relative(OLD_SFT_MAIN_PATH),
                        "sha256": old_sft_main_sha,
                        "row_count": old_sft_main_rows,
                    },
                    {
                        "path": _relative(OLD_SFT_ADVERSARIAL_PATH),
                        "sha256": old_sft_adv_sha,
                        "row_count": old_sft_adv_rows,
                    },
                ],
                "total_row_count": old_sft_main_rows + old_sft_adv_rows,
                "source_mutation_status": "IMMUTABLE_NOT_MODIFIED",
            },
            "s2min_rare_action_v1": {
                "path": _relative(s2min),
                "freeze_json_sha256": freeze_sha,
                "generation_manifest_sha256": manifest_sha,
                "split_proof_sha256": split_sha,
                "tasks_dir_tree_sha256": tree_sha,
                "source_mutation_status": "IMMUTABLE_NOT_MODIFIED_OR_SUPERSEDED",
            },
            "hard_val_v1_prime": {
                "freeze_manifest_path": _relative(hv1p_freeze),
                "panel_176_skeleton_sha256": HARD_VAL_PANEL_SHA256,
                "held_out_escalate_count": FORMAL_ESCALATE_COUNT,
            },
            "p2_admission_v1": {
                "freeze_path": _relative(admission_freeze),
                "freeze_sha256": admission_sha,
            },
            "range80": {
                "path": _relative(range80),
                "sha256": range80_sha,
            },
            "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        },
        "not_modified": True,
    }


def build_bundle() -> dict[str, Any]:
    """Build all contract bytes in memory after full upstream pin verification."""

    ledger = verify_upstream_pins()
    decisions = build_decisions()
    ontology = build_ontology()
    inventory = build_source_inventory()
    role_matrix = build_role_matrix()
    policy = build_policy_identity_contract()
    collision = build_collision_proof_contract()
    red_lines = build_governance_red_lines()

    validate_decisions(decisions)
    validate_ontology(ontology)
    validate_source_inventory(inventory)
    validate_role_matrix(role_matrix)
    validate_policy_identity_contract(policy)
    validate_collision_proof_contract(collision)
    validate_governance_red_lines(red_lines)

    files_core = {
        "decisions.json": decisions,
        "ontology.json": ontology,
        "source_inventory.json": inventory,
        "role_matrix.json": role_matrix,
        "policy_identity_contract.json": policy,
        "collision_proof_contract.json": collision,
        "governance_red_lines.json": red_lines,
        "source_hash_ledger.json": ledger,
    }
    output_bytes = {name: canonical(value) for name, value in files_core.items()}
    output_sha = {name: sha256_bytes(payload) for name, payload in output_bytes.items()}

    freeze_core: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": "FROZEN_CPU_SCIENTIFIC_CONTRACT_ONLY_NO_GENERATION_OR_COMPUTE_AUTHORIZATION",
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "authorization_boundary": {
            "cpu_only": True,
            "cuda": False,
            "k8": False,
            "sft": False,
            "grpo": False,
            "provider_calls": False,
            "task_generation": False,
            "trajectory_generation": False,
            "model_load": False,
            "eval_execution": False,
            "p3_t3_and_later": "NOT_AUTHORIZED",
            "full_hard_val_v2": "DEFERRED_NOT_AUTHORIZED_UNDER_P3",
        },
        "counts": {
            "parent_semantic_families": 3,
            "training_strata": 6,
            "strata_per_family": 2,
            "planned_fwr_per_stratum": ROWS_PER_STRATUM,
            "planned_fwr_per_family": ROWS_PER_FAMILY,
            "planned_fwr_total": PATCH_FWR_TOTAL,
            "retention_total": RETENTION_TOTAL,
            "complete_patch_denominator": PATCH_DENOMINATOR,
            "formal_panel_escalate": FORMAL_ESCALATE_COUNT,
            "formal_panel_absent_delegation_fwr": FORMAL_ABSENT_DELEGATION_COUNT,
            "formal_panel_total": FORMAL_PANEL_TOTAL,
            "surface_diagnostic_total": SURFACE_DIAGNOSTIC_COUNT,
            "governed_roles": len(GOVERNED_ROLES),
            "governance_red_lines": 7,
            "decision_count": 11,
        },
        "parent_family_share_of_patch": {
            family: {"rows": ROWS_PER_FAMILY, "share": ROWS_PER_FAMILY / PATCH_DENOMINATOR, "exact": "48/288"}
            for family in PARENT_SEMANTIC_FAMILIES
        },
        "surface_diagnostic_label": SURFACE_DIAGNOSTIC_LABEL,
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "p2_closure_sha256": P2_CLOSURE_SHA256,
        "output_sha256": output_sha,
        "not_started": [
            "provider calls",
            "task/trajectory generation",
            "CUDA",
            "model load",
            "SFT",
            "K8",
            "Bridge-32",
            "GRPO",
            "C20/C25",
            "eval execution",
            "commit",
            "push",
        ],
    }
    freeze = {**freeze_core, "freeze_contract_sha256": sha256_bytes(canonical(freeze_core))}
    freeze_bytes = canonical(freeze)
    output_bytes["freeze.json"] = freeze_bytes
    output_sha["freeze.json"] = sha256_bytes(freeze_bytes)

    receipt_core = {
        "schema_version": SCHEMA_VERSION,
        "receipt_id": "PLAN030-P3-T2-CPU-CONTRACT-RECEIPT",
        "status": "PASS_CPU_ONLY_SCIENTIFIC_CONTRACT_WRITTEN",
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "counts": freeze_core["counts"],
        "upstream_identity_recheck": ledger["verified"],
        "output_sha256": output_sha,
        "not_started": freeze_core["not_started"],
        "zero_gpu": True,
        "rows_generated": 0,
    }
    return {
        "files": output_bytes,
        "receipt": receipt_core,
        "freeze_sha256": output_sha["freeze.json"],
    }


def _write_stage(path: Path, files: Mapping[str, bytes]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (path / name).write_bytes(payload)


def _install_or_compare(stage: Path, destination: Path, expected_names: set[str]) -> None:
    if destination.exists():
        actual_names = {path.name for path in destination.iterdir() if path.is_file()}
        if actual_names != expected_names:
            raise P3ContractError(f"destination has unexpected file set: {destination}")
        for name in expected_names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise P3ContractError(
                    f"destination bytes differ from deterministic rebuild: {destination / name}"
                )
        return
    os.replace(stage, destination)


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Safely write or byte-compare a fully deterministic additive contract bundle."""

    bundle = build_bundle()
    receipt_core = dict(bundle["receipt"])
    receipt_core["receipt_content_sha256"] = sha256_bytes(canonical(receipt_core))
    receipt_bytes = canonical(receipt_core)
    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent))
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(evidence_stage, {"cpu_contract_receipt.json": receipt_bytes})
        _install_or_compare(data_stage, data_dir, set(OUTPUT_NAMES))
        _install_or_compare(evidence_stage, evidence_dir, set(EVIDENCE_NAMES))
        return {
            "status": "PASS",
            "freeze_sha256": file_sha256(data_dir / "freeze.json"),
            "receipt_sha256": file_sha256(evidence_dir / "cpu_contract_receipt.json"),
            "file_count": len(OUTPUT_NAMES),
            "rows_generated": 0,
        }
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Rebuild in memory and require all persisted contract/evidence bytes match."""

    bundle = build_bundle()
    for name, expected in bundle["files"].items():
        actual = Path(data_dir) / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise P3ContractError(f"persisted contract output drift: {actual}")

    receipt_path = Path(evidence_dir) / "cpu_contract_receipt.json"
    receipt = _json_object(receipt_path)
    claimed = receipt.get("receipt_content_sha256")
    receipt_without_hash = dict(receipt)
    receipt_without_hash.pop("receipt_content_sha256", None)
    if claimed != sha256_bytes(canonical(receipt_without_hash)):
        raise P3ContractError("CPU contract receipt self-hash drift")
    if receipt.get("output_sha256", {}).get("freeze.json") != file_sha256(Path(data_dir) / "freeze.json"):
        raise P3ContractError("CPU contract receipt freeze hash drift")

    freeze = _json_object(Path(data_dir) / "freeze.json")
    freeze_without_hash = dict(freeze)
    contract = freeze_without_hash.pop("freeze_contract_sha256", None)
    if contract != sha256_bytes(canonical(freeze_without_hash)):
        raise P3ContractError("contract freeze self-hash drift")

    # Re-validate structured content from disk.
    validate_decisions(_json_object(Path(data_dir) / "decisions.json"))
    validate_ontology(_json_object(Path(data_dir) / "ontology.json"))
    validate_source_inventory(_json_object(Path(data_dir) / "source_inventory.json"))
    validate_role_matrix(_json_object(Path(data_dir) / "role_matrix.json"))
    validate_policy_identity_contract(_json_object(Path(data_dir) / "policy_identity_contract.json"))
    validate_collision_proof_contract(_json_object(Path(data_dir) / "collision_proof_contract.json"))
    validate_governance_red_lines(_json_object(Path(data_dir) / "governance_red_lines.json"))

    return {
        "status": "PASS",
        "freeze_sha256": file_sha256(Path(data_dir) / "freeze.json"),
        "receipt_sha256": file_sha256(receipt_path),
        "file_count": len(OUTPUT_NAMES),
        "rows_generated": 0,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P3 deterministic CPU scientific contract")
    parser.add_argument("command", choices=("build", "verify"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(argv)
    try:
        result = (
            write_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
            if args.command == "build"
            else verify_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        )
    except P3ContractError as exc:
        print(f"P3_CONTRACT_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
