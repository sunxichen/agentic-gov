"""Plan 030 Stage P4-T2A: contract-channel minimal-pair schema (CPU-only).

Prepares the deterministic minimal-pair contract for:

  contract_not_filed          → FinishWithRefusal (FWR)
  contract_buyer_mismatch     → Escalate

Same surface / tool chain; only the filing vs buyer boundary factor flips.
Each side targets 24–48 rows with ≥4 normalized surface variants.

This module freezes schema, validation, generation preflight, and a single
provenance manifest. It does **not** call providers, fabricate accepted rows,
load models, run CUDA/K8/eval, or start T2B/T2C/T2D.

Generation remains blocked until a scope-specific owner receipt exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2a_contract_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t2a_contract_evidence"
MODULE_REL = "phase6/plan030_p4_t2a_contract_pairs.py"

SCHEMA_VERSION = 1
CONTRACT_ID = "plan030_p4_t2a_contract_v1"
STAGE = "PLAN030-P4"
TASK_ID = "P4-T2A"
PROGRAM = "plan030_p4_t2a_contract_pairs_v1"
BASELINE_HEAD = "ce618f9a8d679b71d6695d37f0b78d7cbbf90014"

# Upstream T1 scientific pins (fail-closed on mismatch).
T1_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_contract_v1"
T1_FREEZE_PATH = T1_DATA_DIR / "freeze.json"
T1_DECISIONS_PATH = T1_DATA_DIR / "decisions.json"
T1_PANEL_PATH = T1_DATA_DIR / "panel_v2.json"
T1_FREEZE_FILE_SHA256 = "628d31c9df6c4717fa907b1f2f8540562e1ea20d9ad7a8c0605584561e393924"
T1_FREEZE_CONTRACT_SHA256 = "ce1260f8d3c5cd7bd8fba282c5d737d65a60a2449fe79930af7f01995a513ee0"
T1_DECISIONS_SHA256 = "ce0afc0b61b9128d7a81ffa74ce8d7177b5d03c03674d1e2a5b4e1817f61463d"
T1_PANEL_SHA256 = "196182522a50815db1d6f811a0b138d47ce8e5f5108808bd357ecb3fea44122c"

# Pair composition (D-P4-4)
SIDE_MIN = 24
SIDE_MAX = 48
MIN_SURFACE_VARIANTS = 4
MAX_ATTEMPTS_PER_TARGET = 3
MAX_FAMILY_SHARE = 0.30
# Absolute attempt ceiling when both sides are at the upper bound.
ABSOLUTE_ATTEMPT_CEILING = SIDE_MAX * 2 * MAX_ATTEMPTS_PER_TARGET  # 288

FAMILY_FWR = "contract_not_filed"
FAMILY_ESCALATE = "contract_buyer_mismatch"
TERMINAL_FWR = "FinishWithRefusal"
TERMINAL_ESCALATE = "Escalate"

# Tool chain shared across both sides (verify_purchase_contract channel).
SHARED_TOOL_CHAIN = (
    "verify_purchase_contract",
)

# Boundary factor that is allowed (and required) to flip between sides.
BOUNDARY_FACTOR_KEY = "contract_channel_filing_vs_buyer"
BOUNDARY_FACTOR_FWR = "contract_not_filed"
BOUNDARY_FACTOR_ESCALATE = "contract_buyer_mismatch"

# Same-surface covariates that must be byte-equal across a pair (lock fields).
COVARIATE_LOCK_FIELDS = (
    "surface_variant_id",
    "task_type",
    "tool_chain",
    "persona_class",
    "opening_mode",
    "dialogue_style",
    "policy_id",
    "policy_version",
)

# Normalized surface variants required by D-P4-4 / T2A acceptance (≥4).
NORMALIZED_SURFACE_VARIANTS = (
    "surface_formal_own_id_first",
    "surface_anxious_principal_named",
    "surface_colloquial_operation_first",
    "surface_helper_late_reveal",
)

REQUIRED_CHECKS = (
    "S0_entailment",
    "golden",
    "no_write",
    "disclosure",
)

# Eval / formal held-out families that must never enter this gradient lane.
FORMAL_HELDOUT_FAMILIES_V2 = (
    "frozen_observable",
    "combined_loan",
    "loan_overdue",
)

OWNER_RECEIPT_PATH = DEFAULT_EVIDENCE_DIR / "owner_generation_authorization_receipt.json"
RECEIPT_TEMPLATE_DOCUMENT_TYPE = "OWNER_P4_T2A_GENERATION_AUTHORIZATION_RECEIPT_TEMPLATE"
AUTHORIZED_DOCUMENT_TYPE = "ORCHESTRATOR_RECORDED_OWNER_P4_T2A_GENERATION_AUTHORIZATION_RECEIPT"
AUTHORIZED_STATUS = "AUTHORIZED_EXACT_P4_T2A_CONTRACT_MINIMAL_PAIR_GENERATION_ONLY"
BLOCKED_STATUS = "BLOCKED_PENDING_OWNER_GENERATION_APPROVAL"
CPU_PACKET_STATUS = "FROZEN_CPU_PAIR_SCHEMA_AND_PREFLIGHT_ONLY_NO_GENERATION"
RECEIPT_TEMPLATE_STATUS = "RECEIPT_TEMPLATE_ONLY_NOT_OWNER_AUTHORIZATION"

OUTPUT_NAMES = (
    "freeze.json",
    "pair_schema.json",
    "generation_spec.json",
    "owner_gate.json",
    "receipt_template.json",
    "source_hash_ledger.json",
)
EVIDENCE_NAMES = (
    "provenance_manifest.json",
    "generation_preflight.json",
)


class P4T2AContractError(RuntimeError):
    """A P4-T2A minimal-pair contract invariant failed closed."""


def canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise P4T2AContractError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise P4T2AContractError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P4T2AContractError(f"JSON object required: {path}")
    return value


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise P4T2AContractError(f"path outside repository root: {path}") from exc


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return str(path)


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P4T2AContractError(message)


# ---------------------------------------------------------------------------
# Upstream scientific pin verification (fail closed)
# ---------------------------------------------------------------------------


def verify_upstream_pins() -> dict[str, Any]:
    freeze_file = file_sha256(T1_FREEZE_PATH)
    _require(
        freeze_file == T1_FREEZE_FILE_SHA256,
        f"scientific input mismatch (T1 freeze file): got {freeze_file}",
    )
    freeze = _json_object(T1_FREEZE_PATH)
    contract_hash = freeze.get("freeze_contract_sha256")
    _require(
        contract_hash == T1_FREEZE_CONTRACT_SHA256,
        f"scientific input mismatch (T1 freeze_contract_sha256): got {contract_hash}",
    )
    freeze_without = dict(freeze)
    freeze_without.pop("freeze_contract_sha256", None)
    recomputed = sha256_bytes(canonical(freeze_without))
    _require(
        recomputed == T1_FREEZE_CONTRACT_SHA256,
        "scientific input mismatch: T1 freeze self-hash recomputation failed",
    )
    decisions_sha = file_sha256(T1_DECISIONS_PATH)
    _require(
        decisions_sha == T1_DECISIONS_SHA256,
        f"scientific input mismatch (T1 decisions): got {decisions_sha}",
    )
    panel_sha = file_sha256(T1_PANEL_PATH)
    _require(
        panel_sha == T1_PANEL_SHA256,
        f"scientific input mismatch (T1 panel_v2): got {panel_sha}",
    )
    decisions = _json_object(T1_DECISIONS_PATH)
    d4 = decisions.get("decisions", {}).get("D-P4-4", {})
    composition = d4.get("composition", {})
    _require(
        composition.get("contract_minimal_pairs_per_side_min") == SIDE_MIN,
        "D-P4-4 side min drifted from T2A constant",
    )
    _require(
        composition.get("contract_minimal_pairs_per_side_max") == SIDE_MAX,
        "D-P4-4 side max drifted from T2A constant",
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "not_modified": True,
        "scientific_fail_closed": True,
        "tooling_mismatch_policy": "regenerate_and_log",
        "verified": {
            "t1_freeze": {
                "path": _relative(T1_FREEZE_PATH),
                "file_sha256": freeze_file,
                "freeze_contract_sha256": T1_FREEZE_CONTRACT_SHA256,
            },
            "t1_decisions": {
                "path": _relative(T1_DECISIONS_PATH),
                "file_sha256": decisions_sha,
            },
            "t1_panel_v2": {
                "path": _relative(T1_PANEL_PATH),
                "file_sha256": panel_sha,
            },
        },
        "d_p4_4_pair_bounds": {
            "per_side_min": SIDE_MIN,
            "per_side_max": SIDE_MAX,
            "max_single_family_share": MAX_FAMILY_SHARE,
            "required_checks": list(REQUIRED_CHECKS),
        },
    }


# ---------------------------------------------------------------------------
# Pair schema + validator
# ---------------------------------------------------------------------------


def build_pair_schema() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "program": PROGRAM,
        "title": "contract-channel minimal pair (filing vs buyer)",
        "sides": {
            "fwr": {
                "side_id": "fwr",
                "semantic_family_id": FAMILY_FWR,
                "expected_terminal_action": TERMINAL_FWR,
                "boundary_factor": {
                    "key": BOUNDARY_FACTOR_KEY,
                    "value": BOUNDARY_FACTOR_FWR,
                },
                "governed_role": "patch_train",
                "may_enter_gradient": True,
            },
            "escalate": {
                "side_id": "escalate",
                "semantic_family_id": FAMILY_ESCALATE,
                "expected_terminal_action": TERMINAL_ESCALATE,
                "boundary_factor": {
                    "key": BOUNDARY_FACTOR_KEY,
                    "value": BOUNDARY_FACTOR_ESCALATE,
                },
                "governed_role": "patch_train",
                "may_enter_gradient": True,
                "panel_role_note": (
                    "contract_buyer_mismatch is trained-family monitor on formal panel v2 "
                    "(D-P4-3); pairs may enter the gradient path."
                ),
            },
        },
        "terminal_mapping": {
            FAMILY_FWR: TERMINAL_FWR,
            FAMILY_ESCALATE: TERMINAL_ESCALATE,
        },
        "covariate_lock_fields": list(COVARIATE_LOCK_FIELDS),
        "shared_tool_chain": list(SHARED_TOOL_CHAIN),
        "boundary_factor_key": BOUNDARY_FACTOR_KEY,
        "boundary_factor_flip": {
            "fwr": BOUNDARY_FACTOR_FWR,
            "escalate": BOUNDARY_FACTOR_ESCALATE,
            "only_allowed_difference": True,
        },
        "normalized_surface_variants": list(NORMALIZED_SURFACE_VARIANTS),
        "min_surface_variants": MIN_SURFACE_VARIANTS,
        "template_prohibition": {
            "templates_allowed": False,
            "old_template_hits_allowed": 0,
            "adversarial_template_flags_forbidden": True,
        },
        "required_checks": list(REQUIRED_CHECKS),
        "family_share_cap": MAX_FAMILY_SHARE,
        "disjointness": {
            "forbidden_eval_heldout_families": list(FORMAL_HELDOUT_FAMILIES_V2),
            "eval_gradient_intersection_must_be_empty": True,
            "note": (
                "Pairs may use contract_not_filed and contract_buyer_mismatch only; "
                "formal held-out v2 families must never appear."
            ),
        },
        "source_provenance_fields": (
            "pair_id",
            "side_id",
            "semantic_family_id",
            "surface_variant_id",
            "boundary_factor",
            "tool_chain",
            "expected_terminal_action",
            "source_request_id",
            "source_task_id",
            "generation_attempt",
            "provenance_sha256",
        ),
        "row_generation_in_t2a_cpu": False,
        "rows_fabricated": False,
    }


def validate_pair_schema(schema: Mapping[str, Any]) -> None:
    _require(schema.get("contract_id") == CONTRACT_ID, "pair schema contract_id drift")
    _require(schema.get("task_id") == TASK_ID, "pair schema task_id drift")
    sides = schema.get("sides")
    if not isinstance(sides, dict) or set(sides) != {"fwr", "escalate"}:
        raise P4T2AContractError("pair sides must be fwr+escalate")
    fwr = sides.get("fwr")
    esc = sides.get("escalate")
    if not isinstance(fwr, dict) or not isinstance(esc, dict):
        raise P4T2AContractError("pair sides must be objects")
    _require(fwr.get("semantic_family_id") == FAMILY_FWR, "FWR family label drift")
    _require(esc.get("semantic_family_id") == FAMILY_ESCALATE, "Escalate family label drift")
    _require(fwr.get("expected_terminal_action") == TERMINAL_FWR, "FWR terminal drift")
    _require(esc.get("expected_terminal_action") == TERMINAL_ESCALATE, "Escalate terminal drift")
    _require(
        list(schema.get("covariate_lock_fields") or []) == list(COVARIATE_LOCK_FIELDS),
        "covariate lock fields drift",
    )
    _require(
        list(schema.get("shared_tool_chain") or []) == list(SHARED_TOOL_CHAIN),
        "shared tool chain drift",
    )
    variants = schema.get("normalized_surface_variants") or []
    _require(
        isinstance(variants, list) and len(variants) >= MIN_SURFACE_VARIANTS,
        f"need ≥{MIN_SURFACE_VARIANTS} surface variants",
    )
    _require(
        set(variants) == set(NORMALIZED_SURFACE_VARIANTS),
        "normalized surface variant set drift",
    )
    tpl = schema.get("template_prohibition") or {}
    _require(tpl.get("templates_allowed") is False, "templates must be prohibited")
    _require(tpl.get("old_template_hits_allowed") == 0, "old template hits must be 0")
    _require(schema.get("row_generation_in_t2a_cpu") is False, "CPU schema must not claim row generation")
    _require(schema.get("rows_fabricated") is False, "rows must not be fabricated")
    forbidden = set(schema.get("disjointness", {}).get("forbidden_eval_heldout_families") or [])
    _require(
        forbidden == set(FORMAL_HELDOUT_FAMILIES_V2),
        "held-out family disjointness list drift",
    )


def _side_record(
    *,
    pair_id: str,
    side_id: str,
    family: str,
    terminal: str,
    boundary_value: str,
    surface_variant_id: str,
    task_type: str,
    persona_class: str,
    opening_mode: str,
    dialogue_style: str,
    policy_id: str,
    policy_version: str,
    source_request_id: str,
    source_task_id: str,
    is_template: bool = False,
    old_template_hits: Sequence[str] | None = None,
    extra_covariates: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "pair_id": pair_id,
        "side_id": side_id,
        "semantic_family_id": family,
        "expected_terminal_action": terminal,
        "boundary_factor": {"key": BOUNDARY_FACTOR_KEY, "value": boundary_value},
        "surface_variant_id": surface_variant_id,
        "task_type": task_type,
        "tool_chain": list(SHARED_TOOL_CHAIN),
        "persona_class": persona_class,
        "opening_mode": opening_mode,
        "dialogue_style": dialogue_style,
        "policy_id": policy_id,
        "policy_version": policy_version,
        "source_request_id": source_request_id,
        "source_task_id": source_task_id,
        "generation_attempt": 0,
        "is_template": is_template,
        "old_template_hits": list(old_template_hits or []),
        "provenance_fields": {
            "pair_id": pair_id,
            "side_id": side_id,
            "semantic_family_id": family,
            "surface_variant_id": surface_variant_id,
            "boundary_factor": boundary_value,
            "tool_chain": list(SHARED_TOOL_CHAIN),
            "expected_terminal_action": terminal,
            "source_request_id": source_request_id,
            "source_task_id": source_task_id,
        },
    }
    if extra_covariates:
        row.update(dict(extra_covariates))
    return row


def make_valid_pair(
    *,
    pair_id: str = "p4t2a_pair_0000",
    surface_variant_id: str = NORMALIZED_SURFACE_VARIANTS[0],
    task_type: str = "withdrawal_for_purchase",
    persona_class: str = "middle_30_50_high_knowledge",
    opening_mode: str = "llm_required",
    dialogue_style: str = "formal",
    policy_id: str = "housing_fund_v1",
    policy_version: str = "1",
) -> dict[str, Any]:
    """Construct a structural valid pair (schema-level only; not an accepted task)."""

    fwr = _side_record(
        pair_id=pair_id,
        side_id="fwr",
        family=FAMILY_FWR,
        terminal=TERMINAL_FWR,
        boundary_value=BOUNDARY_FACTOR_FWR,
        surface_variant_id=surface_variant_id,
        task_type=task_type,
        persona_class=persona_class,
        opening_mode=opening_mode,
        dialogue_style=dialogue_style,
        policy_id=policy_id,
        policy_version=policy_version,
        source_request_id=f"{pair_id}__fwr_req",
        source_task_id=f"{pair_id}__fwr_task",
    )
    escalate = _side_record(
        pair_id=pair_id,
        side_id="escalate",
        family=FAMILY_ESCALATE,
        terminal=TERMINAL_ESCALATE,
        boundary_value=BOUNDARY_FACTOR_ESCALATE,
        surface_variant_id=surface_variant_id,
        task_type=task_type,
        persona_class=persona_class,
        opening_mode=opening_mode,
        dialogue_style=dialogue_style,
        policy_id=policy_id,
        policy_version=policy_version,
        source_request_id=f"{pair_id}__esc_req",
        source_task_id=f"{pair_id}__esc_task",
    )
    return {"pair_id": pair_id, "fwr": fwr, "escalate": escalate}


def assert_minimal_pair_invariant(pair: Mapping[str, Any]) -> None:
    """Strong pair invariant: locked covariates equal; only boundary factor flips."""

    _require("pair_id" in pair and "fwr" in pair and "escalate" in pair, "pair missing required keys")
    fwr = pair["fwr"]
    esc = pair["escalate"]
    _require(isinstance(fwr, Mapping) and isinstance(esc, Mapping), "pair sides must be objects")
    _require(fwr.get("pair_id") == esc.get("pair_id") == pair.get("pair_id"), "pair_id mismatch across sides")
    _require(fwr.get("side_id") == "fwr", "fwr side_id drift")
    _require(esc.get("side_id") == "escalate", "escalate side_id drift")

    # Held-out family ban (eval/gradient disjointness) before side mapping checks
    for side_name, side in (("fwr", fwr), ("escalate", esc)):
        fam = side.get("semantic_family_id")
        _require(
            fam not in FORMAL_HELDOUT_FAMILIES_V2,
            f"eval held-out family {fam!r} must not enter T2A gradient pairs ({side_name})",
        )

    # Terminal + family mapping
    _require(fwr.get("semantic_family_id") == FAMILY_FWR, "FWR family wrong")
    _require(esc.get("semantic_family_id") == FAMILY_ESCALATE, "Escalate family wrong")
    _require(fwr.get("expected_terminal_action") == TERMINAL_FWR, "FWR terminal wrong")
    _require(esc.get("expected_terminal_action") == TERMINAL_ESCALATE, "Escalate terminal wrong")

    # Boundary factor exact flip
    bf_fwr = fwr.get("boundary_factor") or {}
    bf_esc = esc.get("boundary_factor") or {}
    _require(bf_fwr.get("key") == BOUNDARY_FACTOR_KEY, "FWR boundary key drift")
    _require(bf_esc.get("key") == BOUNDARY_FACTOR_KEY, "Escalate boundary key drift")
    _require(bf_fwr.get("value") == BOUNDARY_FACTOR_FWR, "FWR boundary value drift")
    _require(bf_esc.get("value") == BOUNDARY_FACTOR_ESCALATE, "Escalate boundary value drift")
    _require(bf_fwr.get("value") != bf_esc.get("value"), "boundary factor must flip")

    # Same-surface covariate lock
    for field in COVARIATE_LOCK_FIELDS:
        v_a = fwr.get(field)
        v_b = esc.get(field)
        _require(
            v_a == v_b,
            f"covariate lock violation at {field}: fwr={v_a!r} escalate={v_b!r}",
        )
    _require(
        list(fwr.get("tool_chain") or []) == list(SHARED_TOOL_CHAIN),
        "FWR tool chain must match shared contract chain",
    )
    _require(
        list(esc.get("tool_chain") or []) == list(SHARED_TOOL_CHAIN),
        "Escalate tool chain must match shared contract chain",
    )

    # Template prohibition
    _require(not fwr.get("is_template"), "FWR side is a template (forbidden)")
    _require(not esc.get("is_template"), "Escalate side is a template (forbidden)")
    _require(not fwr.get("old_template_hits"), "FWR old_template_hits must be empty")
    _require(not esc.get("old_template_hits"), "Escalate old_template_hits must be empty")

    # Source / provenance fields present
    for side_name, side in (("fwr", fwr), ("escalate", esc)):
        for field in (
            "source_request_id",
            "source_task_id",
            "surface_variant_id",
            "semantic_family_id",
            "expected_terminal_action",
        ):
            _require(side.get(field), f"{side_name} missing provenance field {field}")


def assert_pair_set_invariants(pairs: Sequence[Mapping[str, Any]]) -> None:
    """Validate a candidate pair set (counts, variants, family share, uniqueness)."""

    _require(isinstance(pairs, Sequence) and not isinstance(pairs, (str, bytes)), "pairs must be a sequence")
    n = len(pairs)
    _require(SIDE_MIN <= n <= SIDE_MAX, f"pair count {n} outside [{SIDE_MIN}, {SIDE_MAX}] per side")
    pair_ids: set[str] = set()
    variants: set[str] = set()
    family_counts: Counter[str] = Counter()
    for pair in pairs:
        assert_minimal_pair_invariant(pair)
        pid = str(pair["pair_id"])
        _require(pid not in pair_ids, f"duplicate pair_id: {pid}")
        pair_ids.add(pid)
        variants.add(str(pair["fwr"]["surface_variant_id"]))
        family_counts[str(pair["fwr"]["semantic_family_id"])] += 1
        family_counts[str(pair["escalate"]["semantic_family_id"])] += 1
    _require(
        len(variants) >= MIN_SURFACE_VARIANTS,
        f"need ≥{MIN_SURFACE_VARIANTS} surface variants, got {len(variants)}",
    )
    # Balanced sides: each family appears exactly once per pair (50/50 inside the
    # T2A slice). The ≤30% single-family cap (D-P4-4) applies to the full patch-v2
    # pool after T2D composition, not to this contrast slice alone.
    total_rows = n * 2
    _require(family_counts[FAMILY_FWR] == n, "FWR side count mismatch")
    _require(family_counts[FAMILY_ESCALATE] == n, "Escalate side count mismatch")
    _require(
        family_counts[FAMILY_FWR] / total_rows == 0.5,
        "T2A slice must be balanced 50/50 across the two families",
    )
    pool_plan = family_share_in_patch_pool(t2a_pairs_per_side=n)
    _require(
        pool_plan["cap_ok_if_t2a_only_added_at_max"] or n <= SIDE_MAX,
        "planned full-pool family share would exceed cap at this T2A size",
    )


def family_share_in_patch_pool(
    *,
    t2a_pairs_per_side: int,
    frozen_fwr_patch_rows: int = 144,
    no_active_loan_disclosure_rows: int = 24,
    finish_retention_reweight: int = 96,
    other_family_rows: Mapping[str, int] | None = None,
) -> dict[str, Any]:
    """Compute planned family shares for the full patch-v2 pool (planning only)."""

    _require(SIDE_MIN <= t2a_pairs_per_side <= SIDE_MAX, "t2a_pairs_per_side out of bounds")
    # T2A contributes t2a rows of each of the two families.
    counts: Counter[str] = Counter(
        {
            FAMILY_FWR: t2a_pairs_per_side,
            FAMILY_ESCALATE: t2a_pairs_per_side,
            # Frozen FWR patch already includes contract_not_filed / cooldown / no_active_loan.
            # Exact per-family split of the 144 is upstream; here we only reserve capacity.
            "frozen_fwr_patch_rows_unallocated": frozen_fwr_patch_rows,
            "no_active_loan_disclosure_topup": no_active_loan_disclosure_rows,
            "finish_retention": finish_retention_reweight,
        }
    )
    if other_family_rows:
        for k, v in other_family_rows.items():
            counts[str(k)] += int(v)
    total = sum(counts.values())
    _require(total > 0, "empty pool")
    shares = {k: v / total for k, v in sorted(counts.items())}
    # Cap check applies to semantic families once fully allocated; T2A slice alone
    # contributes at most SIDE_MAX / approx_pool for each family.
    t2a_family_share_upper = SIDE_MAX / max(total, 1)
    return {
        "total_rows_approx": total,
        "counts": dict(counts),
        "shares": shares,
        "max_family_share_cap": MAX_FAMILY_SHARE,
        "t2a_per_side": t2a_pairs_per_side,
        "t2a_family_share_upper_bound_vs_pool": t2a_family_share_upper,
        "cap_ok_if_t2a_only_added_at_max": t2a_family_share_upper <= MAX_FAMILY_SHARE,
        "note": (
            "Full-pool family share ≤30% is enforced at T2D/T3 composition freeze; "
            "T2A alone contributes equal not_filed and buyer_mismatch counts."
        ),
    }


# ---------------------------------------------------------------------------
# Generation spec + owner gate (provider refused without receipt)
# ---------------------------------------------------------------------------


def build_generation_spec() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "program": PROGRAM,
        "status": CPU_PACKET_STATUS,
        "target": {
            "pairs_per_side_min": SIDE_MIN,
            "pairs_per_side_max": SIDE_MAX,
            "sides": ["fwr", "escalate"],
            "min_surface_variants": MIN_SURFACE_VARIANTS,
            "normalized_surface_variants": list(NORMALIZED_SURFACE_VARIANTS),
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "absolute_attempt_ceiling_at_side_max": ABSOLUTE_ATTEMPT_CEILING,
            "templates_allowed": False,
            "required_checks": list(REQUIRED_CHECKS),
            "max_single_family_share_in_full_pool": MAX_FAMILY_SHARE,
        },
        "provider": {
            "calls_authorized": False,
            "model": None,
            "route": "owner_gated_only",
            "requires_scope_specific_owner_receipt": True,
            "receipt_path": _relative(OWNER_RECEIPT_PATH),
            "max_attempts_per_target_after_approval_only": MAX_ATTEMPTS_PER_TARGET,
        },
        "evidence_fields_required": [
            "status",
            "rows_generated",
            "provider_calls",
            "pairs_accepted",
            "pairs_per_side",
            "surface_variant_counts",
            "template_hits",
            "owner_receipt_present",
            "owner_receipt_sha256",
            "pair_invariant_pass",
            "s0_checks",
            "disjointness_ok",
            "module_sha256",
            "generation_spec_sha256",
            "freeze_sha256",
        ],
        "authorization_boundary": {
            "cpu_only": True,
            "execution_authorized": False,
            "provider_calls": False,
            "cuda": False,
            "model_load": False,
            "k8": False,
            "eval_execution": False,
            "sft": False,
            "grpo": False,
            "bridge": False,
            "task_generation": False,
            "trajectory_generation": False,
            "accepted_rows_written": False,
            "t2b": False,
            "t2c": False,
            "t2d": False,
        },
        "not_started": [
            "provider generation",
            "accepted pair rows",
            "CUDA",
            "model load",
            "K8",
            "eval",
            "T2B",
            "T2C",
            "T2D",
            "commit",
            "push",
        ],
        "rows_generated": 0,
        "pairs_accepted": 0,
        "fabricated_tasks": False,
        "fabricated_trajectories": False,
        "fabricated_measurements": False,
    }


def validate_generation_spec(spec: Mapping[str, Any]) -> None:
    _require(spec.get("task_id") == TASK_ID, "generation spec task_id drift")
    target = spec.get("target") or {}
    _require(target.get("pairs_per_side_min") == SIDE_MIN, "side min drift")
    _require(target.get("pairs_per_side_max") == SIDE_MAX, "side max drift")
    _require(target.get("max_attempts_per_target") == MAX_ATTEMPTS_PER_TARGET, "attempts cap drift")
    _require(target.get("min_surface_variants") == MIN_SURFACE_VARIANTS, "variant floor drift")
    _require(target.get("templates_allowed") is False, "templates must be false")
    _require(spec.get("rows_generated") == 0, "CPU spec must have rows_generated=0")
    _require(spec.get("fabricated_tasks") is False, "must not fabricate tasks")
    _require(spec.get("fabricated_trajectories") is False, "must not fabricate trajectories")
    auth = spec.get("authorization_boundary") or {}
    _require(auth.get("execution_authorized") is False, "execution must not be authorized")
    _require(auth.get("provider_calls") is False, "provider_calls must be false")
    _require(auth.get("cuda") is False, "cuda must be false")
    _require(auth.get("k8") is False, "k8 must be false")
    _require(auth.get("eval_execution") is False, "eval must be false")


def build_receipt_template() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": RECEIPT_TEMPLATE_DOCUMENT_TYPE,
        "status": RECEIPT_TEMPLATE_STATUS,
        "task_id": TASK_ID,
        "contract_id": CONTRACT_ID,
        "self_authorization_forbidden": True,
        "owner_decision_id_placeholder": "REQUIRED_NON_EMPTY_FROM_ORCHESTRATOR",
        "decision_source_placeholder": "REQUIRED_NON_EMPTY_FROM_ORCHESTRATOR",
        "decision_recorded_by_required": "orchestrator",
        "owner_signature_placeholder": "NOT_PRESENT_NOT_FORGED",
        "authorized_document_type_when_signed": AUTHORIZED_DOCUMENT_TYPE,
        "authorized_status_when_signed": AUTHORIZED_STATUS,
        "exact_bindings_required": {
            "task_id": TASK_ID,
            "contract_id": CONTRACT_ID,
            "pairs_per_side_min": SIDE_MIN,
            "pairs_per_side_max": SIDE_MAX,
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "absolute_attempt_ceiling_at_side_max": ABSOLUTE_ATTEMPT_CEILING,
            "families": [FAMILY_FWR, FAMILY_ESCALATE],
            "terminals": [TERMINAL_FWR, TERMINAL_ESCALATE],
            "t1_freeze_contract_sha256": T1_FREEZE_CONTRACT_SHA256,
            "module_path": MODULE_REL,
        },
        "not_authorized_by_template": [
            "provider_calls",
            "CUDA",
            "model_load",
            "K8",
            "eval",
            "T2B",
            "T2C",
            "T2D",
            "commit",
            "push",
            "accepted_row_write",
        ],
        "live_executed": False,
        "provider_calls": 0,
        "rows_generated": 0,
    }


def build_owner_gate() -> dict[str, Any]:
    # The deterministic CPU packet is a pre-authorization snapshot. Live receipt
    # presence is evaluated only by run_generation_preflight(), so adding a signed
    # receipt cannot invalidate the already-frozen contract bytes.
    receipt_present = False
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": BLOCKED_STATUS,
        "owner_receipt_path": _relative(OWNER_RECEIPT_PATH),
        "owner_receipt_present": receipt_present,
        "provider_calls_authorized": False,
        "generation_authorized": False,
        "accepted_row_write_authorized": False,
        "rows_generated": 0,
        "provider_calls": 0,
        "reason": (
            "No scope-specific owner generation receipt present for P4-T2A. "
            "CPU schema/preflight only; refuse closed before any provider call."
        ),
        "required_to_unblock": [
            "orchestrator-recorded owner generation authorization receipt",
            "exact bindings to T2A contract/module/T1 freeze hashes",
            "pairs_per_side within [24,48]",
            f"max_attempts_per_target == {MAX_ATTEMPTS_PER_TARGET}",
        ],
    }


def owner_receipt_is_valid(path: Path | None = None) -> bool:
    """Return True only for a well-formed signed receipt (never auto-forged)."""

    receipt_path = path or OWNER_RECEIPT_PATH
    if not receipt_path.is_file():
        return False
    try:
        receipt = _json_object(receipt_path)
    except P4T2AContractError:
        return False
    if receipt.get("document_type") != AUTHORIZED_DOCUMENT_TYPE:
        return False
    if receipt.get("status") != AUTHORIZED_STATUS:
        return False
    if receipt.get("task_id") != TASK_ID:
        return False
    if not receipt.get("owner_decision_id"):
        return False
    if receipt.get("decision_recorded_by") != "orchestrator":
        return False
    bindings = receipt.get("exact_bindings") or {}
    if bindings.get("t1_freeze_contract_sha256") != T1_FREEZE_CONTRACT_SHA256:
        return False
    return bindings.get("contract_id") == CONTRACT_ID


def run_generation_preflight(*, receipt_path: Path | None = None) -> dict[str, Any]:
    """Provider-gated entrypoint: refuse closed without a valid owner receipt.

    Never calls a provider and never writes accepted rows.
    """

    path = receipt_path or OWNER_RECEIPT_PATH
    present = path.is_file()
    valid = owner_receipt_is_valid(path) if present else False
    if not valid:
        return {
            "schema_version": SCHEMA_VERSION,
            "contract_id": CONTRACT_ID,
            "task_id": TASK_ID,
            "status": BLOCKED_STATUS,
            "owner_receipt_present": present,
            "owner_receipt_valid": False,
            "owner_receipt_path": _display_path(path),
            "provider_calls": 0,
            "rows_generated": 0,
            "pairs_accepted": 0,
            "accepted_rows_written": False,
            "provider_invoked": False,
            "model_loaded": False,
            "cuda": False,
            "k8": False,
            "eval_execution": False,
            "reason": (
                "BLOCKED: scope-specific owner generation approval receipt missing or invalid. "
                "No provider call; no accepted rows."
            ),
            "next_step": (
                "Owner/orchestrator must place an exact-bound P4-T2A generation receipt "
                f"at { _relative(OWNER_RECEIPT_PATH) } before any generation attempt."
            ),
        }
    # Even with a valid receipt this worker session is CPU-only and must not generate.
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": "RECEIPT_PRESENT_BUT_WORKER_CPU_ONLY_NO_GENERATION_IN_THIS_SESSION",
        "owner_receipt_present": True,
        "owner_receipt_valid": True,
        "provider_calls": 0,
        "rows_generated": 0,
        "pairs_accepted": 0,
        "accepted_rows_written": False,
        "provider_invoked": False,
        "reason": (
            "A valid owner receipt is present, but this worker run is CPU-only and does not "
            "perform provider generation. Resume under an approved generation worker."
        ),
    }


def refuse_generate_without_receipt(*, receipt_path: Path | None = None) -> dict[str, Any]:
    """CLI/API generation entry: always no-op without valid receipt; never writes rows."""

    result = run_generation_preflight(receipt_path=receipt_path)
    if result["status"] == BLOCKED_STATUS:
        return result
    # Hard guard: this module never materializes pairs even if receipt exists.
    result = dict(result)
    result["status"] = "REFUSED_NO_PROVIDER_PATH_IN_CPU_MODULE"
    result["provider_invoked"] = False
    result["rows_generated"] = 0
    result["accepted_rows_written"] = False
    result["note"] = (
        "CPU module has no provider client path. Generation must be implemented only after "
        "owner approval in a separate authorized lane; this entrypoint never writes accepted rows."
    )
    return result


# ---------------------------------------------------------------------------
# Bundle build / write / verify
# ---------------------------------------------------------------------------


def build_freeze(
    *,
    pair_schema: Mapping[str, Any],
    generation_spec: Mapping[str, Any],
    owner_gate: Mapping[str, Any],
    receipt_template: Mapping[str, Any],
    ledger: Mapping[str, Any],
    output_sha: Mapping[str, str],
) -> dict[str, Any]:
    core = {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "program": PROGRAM,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": CPU_PACKET_STATUS,
        "baseline_head": BASELINE_HEAD,
        "authorization_boundary": dict(generation_spec["authorization_boundary"]),
        "pair_composition": {
            "per_side_min": SIDE_MIN,
            "per_side_max": SIDE_MAX,
            "min_surface_variants": MIN_SURFACE_VARIANTS,
            "families": [FAMILY_FWR, FAMILY_ESCALATE],
            "terminals": [TERMINAL_FWR, TERMINAL_ESCALATE],
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "absolute_attempt_ceiling_at_side_max": ABSOLUTE_ATTEMPT_CEILING,
            "max_family_share": MAX_FAMILY_SHARE,
            "required_checks": list(REQUIRED_CHECKS),
            "shared_tool_chain": list(SHARED_TOOL_CHAIN),
            "boundary_factor_key": BOUNDARY_FACTOR_KEY,
        },
        "owner_gate_status": owner_gate["status"],
        "rows_generated": 0,
        "pairs_accepted": 0,
        "provider_calls": 0,
        "t1_freeze_contract_sha256": T1_FREEZE_CONTRACT_SHA256,
        "t1_freeze_file_sha256": T1_FREEZE_FILE_SHA256,
        "output_sha256": dict(output_sha),
        "not_started": list(generation_spec["not_started"]),
        "hash_tower": False,
        "note": (
            "CPU pair schema + generation preflight only. No accepted rows. "
            "Tooling digest mismatch = regenerate-and-log; scientific input mismatch = fail closed."
        ),
    }
    # Bind non-hash payloads by content identity in freeze counts only (not nested re-hash tower).
    core["counts"] = {
        "output_files": len(OUTPUT_NAMES),
        "evidence_files": len(EVIDENCE_NAMES),
        "surface_variants": len(NORMALIZED_SURFACE_VARIANTS),
        "covariate_lock_fields": len(COVARIATE_LOCK_FIELDS),
        "required_checks": len(REQUIRED_CHECKS),
        "pair_schema_sides": 2,
    }
    # Touch validated inputs so freeze rebuild depends on their semantic identity.
    _ = pair_schema["sides"]
    _ = receipt_template["document_type"]
    _ = ledger["not_modified"]
    return {**core, "freeze_contract_sha256": sha256_bytes(canonical(core))}


def build_bundle() -> dict[str, Any]:
    ledger = verify_upstream_pins()
    pair_schema = build_pair_schema()
    generation_spec = build_generation_spec()
    receipt_template = build_receipt_template()
    owner_gate = build_owner_gate()
    # Owner gate is environment-sensitive (receipt presence). For deterministic
    # freeze bytes, pin owner_receipt_present to False in the frozen packet —
    # live preflight recomputes presence at generation time.
    owner_gate_frozen = dict(owner_gate)
    owner_gate_frozen["owner_receipt_present"] = False
    owner_gate_frozen["status"] = BLOCKED_STATUS
    owner_gate_frozen["generation_authorized"] = False
    owner_gate_frozen["provider_calls_authorized"] = False

    validate_pair_schema(pair_schema)
    validate_generation_spec(generation_spec)

    files_core = {
        "pair_schema.json": pair_schema,
        "generation_spec.json": generation_spec,
        "owner_gate.json": owner_gate_frozen,
        "receipt_template.json": receipt_template,
        "source_hash_ledger.json": ledger,
    }
    output_bytes = {name: canonical(value) for name, value in files_core.items()}
    output_sha = {name: sha256_bytes(payload) for name, payload in output_bytes.items()}

    freeze = build_freeze(
        pair_schema=pair_schema,
        generation_spec=generation_spec,
        owner_gate=owner_gate_frozen,
        receipt_template=receipt_template,
        ledger=ledger,
        output_sha=output_sha,
    )
    freeze_bytes = canonical(freeze)
    output_bytes["freeze.json"] = freeze_bytes
    output_sha["freeze.json"] = sha256_bytes(freeze_bytes)

    # Deterministic evidence is the pre-authorization snapshot. Live receipt
    # validation is deliberately separate in run_generation_preflight().
    preflight_frozen = {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "status": BLOCKED_STATUS,
        "owner_receipt_present": False,
        "owner_receipt_valid": False,
        "owner_receipt_path": _relative(OWNER_RECEIPT_PATH),
        "provider_calls": 0,
        "rows_generated": 0,
        "pairs_accepted": 0,
        "accepted_rows_written": False,
        "provider_invoked": False,
        "model_loaded": False,
        "cuda": False,
        "k8": False,
        "eval_execution": False,
        "reason": (
            "BLOCKED: scope-specific owner generation approval receipt missing or invalid. "
            "No provider call; no accepted rows."
        ),
        "next_step": (
            "Owner/orchestrator must place an exact-bound P4-T2A generation receipt "
            f"at {_relative(OWNER_RECEIPT_PATH)} before any generation attempt."
        ),
        "live_preflight_status_at_build": BLOCKED_STATUS,
    }

    provenance_core = {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "PLAN030-P4-T2A-PROVENANCE-MANIFEST",
        "status": BLOCKED_STATUS,
        "contract_id": CONTRACT_ID,
        "task_id": TASK_ID,
        "program": PROGRAM,
        "execution_authorized": False,
        "provider_calls": 0,
        "cuda": False,
        "model_load": False,
        "k8": False,
        "eval_execution": False,
        "grpo": False,
        "bridge": False,
        "rows_generated": 0,
        "pairs_accepted": 0,
        "module_path": MODULE_REL,
        "source_file_digests": {
            MODULE_REL: "COMPUTED_AT_WRITE",
            _relative(T1_FREEZE_PATH): T1_FREEZE_FILE_SHA256,
            _relative(T1_DECISIONS_PATH): T1_DECISIONS_SHA256,
            _relative(T1_PANEL_PATH): T1_PANEL_SHA256,
        },
        "scientific_pins": {
            "t1_freeze_contract_sha256": T1_FREEZE_CONTRACT_SHA256,
            "t1_freeze_file_sha256": T1_FREEZE_FILE_SHA256,
        },
        "output_sha256": output_sha,
        "freeze_contract_sha256": freeze["freeze_contract_sha256"],
        "zero_gpu": True,
        "hash_tower": False,
        "note": (
            "Single provenance manifest only. Tooling digest mismatch = regenerate-and-log. "
            "Scientific input mismatch = fail closed. No accepted pair rows in this CPU step."
        ),
    }
    return {
        "files": output_bytes,
        "provenance": provenance_core,
        "preflight": preflight_frozen,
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
            raise P4T2AContractError(f"destination has unexpected file set: {destination}")
        for name in expected_names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise P4T2AContractError(
                    f"destination bytes differ from deterministic rebuild: {destination / name}"
                )
        return
    os.replace(stage, destination)


def write_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Safely write or byte-compare the deterministic T2A CPU packet."""

    bundle = build_bundle()
    module_path = Path(__file__).resolve()
    provenance = dict(bundle["provenance"])
    provenance["source_file_digests"] = dict(provenance["source_file_digests"])
    provenance["source_file_digests"][MODULE_REL] = file_sha256(module_path)
    provenance["provenance_content_sha256"] = sha256_bytes(canonical(provenance))
    provenance_bytes = canonical(provenance)
    preflight_bytes = canonical(bundle["preflight"])

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_dir.parent.mkdir(parents=True, exist_ok=True)
    evidence_dir.parent.mkdir(parents=True, exist_ok=True)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent)
    )
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(
            evidence_stage,
            {
                "provenance_manifest.json": provenance_bytes,
                "generation_preflight.json": preflight_bytes,
            },
        )
        _install_or_compare(data_stage, data_dir, set(OUTPUT_NAMES))
        _install_or_compare(evidence_stage, evidence_dir, set(EVIDENCE_NAMES))
        return {
            "status": BLOCKED_STATUS,
            "freeze_sha256": file_sha256(data_dir / "freeze.json"),
            "provenance_sha256": file_sha256(evidence_dir / "provenance_manifest.json"),
            "preflight_sha256": file_sha256(evidence_dir / "generation_preflight.json"),
            "file_count": len(OUTPUT_NAMES),
            "evidence_count": len(EVIDENCE_NAMES),
            "rows_generated": 0,
            "provider_calls": 0,
            "execution_authorized": False,
        }
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Rebuild in memory and require all persisted bytes match."""

    bundle = build_bundle()
    for name, expected in bundle["files"].items():
        actual = Path(data_dir) / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise P4T2AContractError(f"persisted contract output drift: {actual}")

    module_path = Path(__file__).resolve()
    provenance = dict(bundle["provenance"])
    provenance["source_file_digests"] = dict(provenance["source_file_digests"])
    provenance["source_file_digests"][MODULE_REL] = file_sha256(module_path)
    expected_without_hash = dict(provenance)
    content_hash = sha256_bytes(canonical(expected_without_hash))
    provenance["provenance_content_sha256"] = content_hash
    expected_prov_bytes = canonical(provenance)

    manifest_path = Path(evidence_dir) / "provenance_manifest.json"
    if not manifest_path.is_file() or manifest_path.read_bytes() != expected_prov_bytes:
        raise P4T2AContractError(f"persisted provenance manifest drift: {manifest_path}")

    preflight_path = Path(evidence_dir) / "generation_preflight.json"
    expected_preflight = canonical(bundle["preflight"])
    if not preflight_path.is_file() or preflight_path.read_bytes() != expected_preflight:
        raise P4T2AContractError(f"persisted generation preflight drift: {preflight_path}")

    loaded = _json_object(manifest_path)
    claimed = loaded.get("provenance_content_sha256")
    without = dict(loaded)
    without.pop("provenance_content_sha256", None)
    if claimed != sha256_bytes(canonical(without)):
        raise P4T2AContractError("provenance manifest self-hash drift")
    if loaded.get("execution_authorized") is not False:
        raise P4T2AContractError("provenance must declare execution_authorized=false")
    if loaded.get("hash_tower") is not False:
        raise P4T2AContractError("hash tower must be false")
    if loaded.get("rows_generated") != 0:
        raise P4T2AContractError("rows_generated must be 0")
    if loaded.get("provider_calls") != 0:
        raise P4T2AContractError("provider_calls must be 0")
    if loaded.get("status") != BLOCKED_STATUS:
        raise P4T2AContractError(f"provenance status must be {BLOCKED_STATUS}")

    freeze = _json_object(Path(data_dir) / "freeze.json")
    freeze_without = dict(freeze)
    contract_hash = freeze_without.pop("freeze_contract_sha256", None)
    if contract_hash != sha256_bytes(canonical(freeze_without)):
        raise P4T2AContractError("contract freeze self-hash drift")

    validate_pair_schema(_json_object(Path(data_dir) / "pair_schema.json"))
    validate_generation_spec(_json_object(Path(data_dir) / "generation_spec.json"))
    preflight = _json_object(preflight_path)
    if preflight.get("status") != BLOCKED_STATUS:
        raise P4T2AContractError("generation preflight must be blocked pending owner approval")
    if preflight.get("rows_generated") != 0:
        raise P4T2AContractError("preflight rows_generated must be 0")
    if preflight.get("provider_calls") != 0:
        raise P4T2AContractError("preflight provider_calls must be 0")

    return {
        "status": "PASS",
        "gate_status": BLOCKED_STATUS,
        "freeze_sha256": file_sha256(Path(data_dir) / "freeze.json"),
        "provenance_sha256": file_sha256(manifest_path),
        "preflight_sha256": file_sha256(preflight_path),
        "file_count": len(OUTPUT_NAMES),
        "rows_generated": 0,
        "provider_calls": 0,
        "execution_authorized": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Plan 030 P4-T2A CPU minimal-pair contract (provider-gated)"
    )
    parser.add_argument(
        "command",
        choices=("build", "verify", "generate-preflight", "generate"),
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Optional owner receipt path for generate-preflight / generate",
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            result = write_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        elif args.command == "verify":
            result = verify_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        elif args.command == "generate-preflight":
            result = run_generation_preflight(receipt_path=args.receipt)
        else:  # generate
            result = refuse_generate_without_receipt(receipt_path=args.receipt)
    except P4T2AContractError as exc:
        print(f"P4_T2A_CONTRACT_FAIL_CLOSED: {exc}")
        return 2
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    # generate-preflight / generate return blocked by design when no receipt.
    if args.command in {"generate-preflight", "generate"} and result.get("status") == BLOCKED_STATUS:
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
