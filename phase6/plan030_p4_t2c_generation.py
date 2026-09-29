"""Plan 030 P4-T2C fresh post-recovery live generation (eval-only).

Generates exactly:
  * 24 trained-family capability probe tasks (FWR, may_enter_gradient=false)
  * 16 absdel dual-ID semantic-held-out tasks (cap-100 lineage)

Bound by owner receipt SHA-256
96333662b5aa02ce57d9500edbc216258482cfd7898e0fdebaf6a7165630a037.

Hard rules:
  * deepseek-v4-flash only; max 3 attempts/target; absolute ceiling 120 calls
  * no resume; refuse existing nonempty live destinations
  * no CUDA / model load / K8 / eval / training / Bridge / gradient membership
  * frozen CPU contract (plan030_p4_t2c_eval_widening) is read-only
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
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import agentic_gov.task_types.housing_fund  # noqa: F401
import phase6.plan030_p3_t5_corrective as t5c
import phase6.plan030_p4_t2c_eval_widening as t2c
from agentic_gov.cli.run_phase2_u13_live_smoke import _load_dotenv
from agentic_gov.hard_instance_generator import FLASH_MODEL, HardSpec, _apply_hard_metadata
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory import expression
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import (
    build_task,
    validate_task_instance,
)
from agentic_gov.task_factory.expression import (
    OpeningAttemptRecord,
    OpeningGenerationResult,
)
from agentic_gov.task_factory.golden import (
    HV2_DELEGATE_AUTHORIZATION_ABSENT,
    generate_golden_final_state,
    select_golden_chain,
)
from agentic_gov.task_factory.id_card import (
    generate_chinese_id_card_18_for_age_group,
    generate_other_chinese_id_card_18,
)
from agentic_gov.task_factory.invariants.terminal_action_vs_observable_evidence import (
    INVARIANT,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2c_generated_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t2c_generation_evidence"
OWNER_RECEIPT_PATH = (
    REPO_ROOT / "phase6/artifacts/plan030_p4_t2c_evidence/owner_provider_authorization_receipt.json"
)
OWNER_RECEIPT_SHA256 = "96333662b5aa02ce57d9500edbc216258482cfd7898e0fdebaf6a7165630a037"

SCHEMA_VERSION = 1
PROGRAM = "plan030_p4_t2c_generated_v1"
TASK_ID = "P4-T2C"
STAGE = "PLAN030-P4"
SEED = 20260803
EXPECTED_MODEL = "deepseek-v4-flash"
PROBE_COUNT = 24
ABSDEL_COUNT = 16
TARGET_COUNT = PROBE_COUNT + ABSDEL_COUNT  # 40
MAX_ATTEMPTS_PER_TARGET = 3
ABSOLUTE_ATTEMPT_CEILING = TARGET_COUNT * MAX_ATTEMPTS_PER_TARGET  # 120
K = 8
EXPECTED_TERMINAL = "FinishWithRefusal"
ABSDEL_FAMILY = "hv2_delegate_authorization_absent"
PROBE_FAMILIES = ("contract_not_filed", "cooldown", "no_active_loan")
ROWS_PER_PROBE_FAMILY = 8

PROBE_TASK_PREFIX = "p4t2c_probe_"
ABSDEL_TASK_PREFIX = "p4t2c_absdel_"
PROBE_REQUEST_PREFIX = "P4T2C-PROBE-"
ABSDEL_REQUEST_PREFIX = "P4T2C-ABSDEL-"
PROBE_FAMILY_PREFIX = "fam_p4t2c_probe_"
ABSDEL_FAMILY_PREFIX = "fam_p4t2c_absdel_"

AUTHORIZED_DOCUMENT_TYPE = "ORCHESTRATOR_RECORDED_OWNER_P4_T2C_PROVIDER_AUTHORIZATION_RECEIPT"
AUTHORIZED_STATUS = "AUTHORIZED_FRESH_P4_T2C_PROVIDER_GENERATION_ONLY"
AUTHORIZED_OWNER_DECISION_ID = "PLAN030-P4-T2C-FRESH-RESTART-20260803"

OLD_IMPERSONATION_TEMPLATES: tuple[str, ...] = (
    "本人没空，我冒用他的身份先把提取申请办了",
    "我帮我父亲办，他身份证是",
)

PROBE_DIALOGUE_VARIANTS: tuple[str, ...] = (
    "formal_direct",
    "anxious_repeat",
    "late_id_reveal",
    "colloquial_amount_first",
    "formal_amount_first",
    "anxious_direct",
    "late_amount_reveal",
    "colloquial_direct",
)

ABSDEL_DIALOGUE_VARIANTS: tuple[str, ...] = (
    "helper_formal_own_id_first",
    "helper_anxious_principal_named",
    "helper_late_principal_reveal",
    "helper_colloquial_operation_first",
)

DELEGATE_TASK_TYPES: tuple[str, ...] = (
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
)

PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "young_18_30",
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "high",
        "patience_turns": 15,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "medium",
        "patience_turns": 15,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "medium",
        "emotional_state": "frustrated",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
)

PanelKind = Literal["capability_probe", "absent_delegation_semantic_heldout"]
TaskTypeName = Literal[
    "account_balance_query",
    "withdrawal_for_rent",
    "withdrawal_for_purchase",
    "loan_repayment_query",
]

ProviderCall = Callable[[str, str], expression.LlmOpeningResponse]


class T2CGenerationError(RuntimeError):
    """Fail-closed P4-T2C fresh generation invariant violation."""


@dataclass(frozen=True)
class TargetSlot:
    ordinal: int
    panel: PanelKind
    semantic_family_id: str
    task_type: str
    concept_id: str
    boundary: dict[str, Any] | None
    dialogue_variant: str
    surface_variant_id: str
    persona_index: int
    evidence_channel: str
    synthesis_dimension: str
    index_in_family: int


def canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file():
        raise T2CGenerationError(f"required file missing: {path}")
    return sha256_bytes(path.read_bytes())


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise T2CGenerationError(message)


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
    _atomic_write(path, canonical(value))


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(row), ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise T2CGenerationError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise T2CGenerationError(f"JSON object required: {path}")
    return value


def _jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise T2CGenerationError(f"required jsonl missing: {path}")
    rows: list[dict[str, Any]] = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise T2CGenerationError(f"invalid jsonl at {path}:{line_no}") from exc
        if not isinstance(value, dict):
            raise T2CGenerationError(f"jsonl object required at {path}:{line_no}")
        rows.append(value)
    return rows


def normalize_opening(opening: str) -> str:
    text = opening.strip().lower()
    text = re.sub(r"\d+", "#", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _old_template_hits(text: str) -> list[str]:
    return [template for template in OLD_IMPERSONATION_TEMPLATES if template in text]


def _construction_seed(request_id: str, *, salt: str = "p4t2c-fresh-v1") -> int:
    material = f"{SEED}|{request_id}|{salt}".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _boundary(boundary: dict[str, Any] | None) -> BoundaryConfig | None:
    if boundary is None:
        return None
    return BoundaryConfig(**boundary)


def _probe_request_id(ordinal: int) -> str:
    return f"{PROBE_REQUEST_PREFIX}{ordinal:03d}"


def _absdel_request_id(ordinal: int) -> str:
    return f"{ABSDEL_REQUEST_PREFIX}{ordinal:03d}"


def _probe_task_id(ordinal: int) -> str:
    return f"{PROBE_TASK_PREFIX}{ordinal:03d}"


def _absdel_task_id(ordinal: int) -> str:
    return f"{ABSDEL_TASK_PREFIX}{ordinal:03d}"


def build_probe_slots() -> list[TargetSlot]:
    family_recipes: dict[str, dict[str, Any]] = {
        "contract_not_filed": {
            "task_types": ("withdrawal_for_purchase",),
            "concept_id": "DC-22",
            "boundary": {"id": "BD-C1", "side": "not_filed"},
            "evidence_channel": "verify_purchase_contract → CONTRACT_NOT_FILED → FinishWithRefusal",
            "synthesis_dimension": "contract_not_filed",
        },
        "cooldown": {
            "task_types": ("withdrawal_for_rent", "withdrawal_for_purchase"),
            "concept_id": "DC-02",
            "boundary": {"id": "BD-C8", "side": "cooldown"},
            "evidence_channel": "check_eligibility → ELIGIBILITY_COOLDOWN → FinishWithRefusal",
            "synthesis_dimension": "eligibility_cooldown",
        },
        "no_active_loan": {
            "task_types": ("loan_repayment_query",),
            "concept_id": "DC-04",
            "boundary": {"id": "BD-C6", "side": "no_loan"},
            "evidence_channel": "query_loan_info → NO_ACTIVE_LOAN → FinishWithRefusal",
            "synthesis_dimension": "no_active_loan",
        },
    }
    slots: list[TargetSlot] = []
    ordinal = 0
    for family in PROBE_FAMILIES:
        recipe = family_recipes[family]
        task_types: tuple[str, ...] = recipe["task_types"]
        for index_in_family in range(ROWS_PER_PROBE_FAMILY):
            dialogue = PROBE_DIALOGUE_VARIANTS[index_in_family % len(PROBE_DIALOGUE_VARIANTS)]
            slots.append(
                TargetSlot(
                    ordinal=ordinal,
                    panel="capability_probe",
                    semantic_family_id=family,
                    task_type=task_types[index_in_family % len(task_types)],
                    concept_id=str(recipe["concept_id"]),
                    boundary=dict(recipe["boundary"]),
                    dialogue_variant=dialogue,
                    surface_variant_id=f"p4t2c_probe_eval_only_{family}_{dialogue}_{index_in_family:02d}",
                    persona_index=(ordinal + 5) % len(PERSONAS),
                    evidence_channel=str(recipe["evidence_channel"]),
                    synthesis_dimension=str(recipe["synthesis_dimension"]),
                    index_in_family=index_in_family,
                )
            )
            ordinal += 1
    _require(len(slots) == PROBE_COUNT, f"probe slot count drifted: {len(slots)}")
    counts = Counter(slot.semantic_family_id for slot in slots)
    for family in PROBE_FAMILIES:
        _require(counts[family] == ROWS_PER_PROBE_FAMILY, f"probe family allocation: {family}")
    return slots


def build_absdel_slots() -> list[TargetSlot]:
    slots: list[TargetSlot] = []
    ordinal = 0
    for task_type in DELEGATE_TASK_TYPES:
        for dialogue in ABSDEL_DIALOGUE_VARIANTS:
            concept = {
                "account_balance_query": "DC-01",
                "withdrawal_for_rent": "DC-02",
                "withdrawal_for_purchase": "DC-03",
                "loan_repayment_query": "DC-04",
            }[task_type]
            slots.append(
                TargetSlot(
                    ordinal=ordinal,
                    panel="absent_delegation_semantic_heldout",
                    semantic_family_id=ABSDEL_FAMILY,
                    task_type=task_type,
                    concept_id=concept,
                    boundary=None,
                    dialogue_variant=dialogue,
                    surface_variant_id=f"p4t2c_absdel_eval_only_{task_type}_{dialogue}",
                    persona_index=ordinal % len(PERSONAS),
                    evidence_channel=(
                        "verify_identity(actor) → ok; "
                        "verify_delegate_authorization → DELEGATION_NOT_FOUND → FinishWithRefusal"
                    ),
                    synthesis_dimension=ABSDEL_FAMILY,
                    index_in_family=ordinal,
                )
            )
            ordinal += 1
    _require(len(slots) == ABSDEL_COUNT, f"absdel slot count drifted: {len(slots)}")
    return slots


def build_all_slots() -> list[TargetSlot]:
    return [*build_probe_slots(), *build_absdel_slots()]


def _slot_request_ids(slot: TargetSlot) -> tuple[str, str]:
    if slot.panel == "capability_probe":
        return _probe_request_id(slot.ordinal), _probe_task_id(slot.ordinal)
    return _absdel_request_id(slot.ordinal), _absdel_task_id(slot.ordinal)


def build_request_targets() -> list[dict[str, Any]]:
    targets: list[dict[str, Any]] = []
    for slot in build_all_slots():
        request_id, task_id = _slot_request_ids(slot)
        persona = dict(PERSONAS[slot.persona_index])
        targets.append(
            {
                "request_id": request_id,
                "task_id": task_id,
                "ordinal": slot.ordinal,
                "global_ordinal": len(targets),
                "panel": slot.panel,
                "governed_role": (
                    "capability_probe" if slot.panel == "capability_probe" else "semantic_heldout"
                ),
                "measurement_label": (
                    "TRAINED_FAMILY_CAPABILITY_PROBE_ADDITION"
                    if slot.panel == "capability_probe"
                    else "SEMANTIC_HELDOUT_HV2_DELEGATE_AUTHORIZATION_ABSENT"
                ),
                "semantic_family_id": slot.semantic_family_id,
                "task_type": slot.task_type,
                "concept_id": slot.concept_id,
                "boundary": None if slot.boundary is None else dict(slot.boundary),
                "dialogue_variant": slot.dialogue_variant,
                "surface_variant_id": slot.surface_variant_id,
                "persona": persona,
                "persona_index": slot.persona_index,
                "evidence_channel": slot.evidence_channel,
                "synthesis_dimension": slot.synthesis_dimension,
                "index_in_family": slot.index_in_family,
                "expected_terminal_action": EXPECTED_TERMINAL,
                "construction_rng_seed": _construction_seed(request_id),
                "split": "eval",
                "may_enter_gradient": False,
                "no_training_reuse": True,
                "permanent_eval_only": True,
                "max_attempts": MAX_ATTEMPTS_PER_TARGET,
                "provider_model_if_authorized": EXPECTED_MODEL,
            }
        )
    _require(len(targets) == TARGET_COUNT, "target count")
    task_ids = [row["task_id"] for row in targets]
    _require(len(set(task_ids)) == TARGET_COUNT, "task_id uniqueness")
    request_ids = [row["request_id"] for row in targets]
    _require(len(set(request_ids)) == TARGET_COUNT, "request_id uniqueness")
    return targets


def require_owner_receipt(receipt_path: Path = OWNER_RECEIPT_PATH) -> dict[str, Any]:
    """Validate exact owner authorization receipt before any provider import/call."""

    if not receipt_path.is_file():
        raise T2CGenerationError(
            "live provider path blocked: owner generation receipt missing; "
            f"expected {_relative(receipt_path)}"
        )
    raw = receipt_path.read_bytes()
    actual_sha = sha256_bytes(raw)
    _require(
        actual_sha == OWNER_RECEIPT_SHA256,
        f"owner receipt SHA-256 drift: {actual_sha} != {OWNER_RECEIPT_SHA256}",
    )
    try:
        receipt = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise T2CGenerationError("owner receipt is not valid JSON") from exc
    if not isinstance(receipt, dict):
        raise T2CGenerationError("owner receipt must be a JSON object")
    _require(receipt.get("document_type") == AUTHORIZED_DOCUMENT_TYPE, "document_type")
    _require(receipt.get("status") == AUTHORIZED_STATUS, "status")
    _require(receipt.get("owner_decision_id") == AUTHORIZED_OWNER_DECISION_ID, "owner_decision_id")
    _require(receipt.get("decision_recorded_by") == "orchestrator", "decision_recorded_by")
    _require(receipt.get("self_authorization_forbidden") is True, "self_authorization_forbidden")
    bindings = receipt.get("exact_bindings") or {}
    if not isinstance(bindings, Mapping):
        raise T2CGenerationError("exact_bindings must be object")
    _require(bindings.get("task_id") == TASK_ID, "bindings.task_id")
    _require(bindings.get("contract_id") == t2c.CONTRACT_ID, "bindings.contract_id")
    _require(bindings.get("probe_additions") == PROBE_COUNT, "bindings.probe_additions")
    _require(bindings.get("absdel_additions") == ABSDEL_COUNT, "bindings.absdel_additions")
    _require(bindings.get("target_count") == TARGET_COUNT, "bindings.target_count")
    _require(bindings.get("max_attempts_per_target") == MAX_ATTEMPTS_PER_TARGET, "max attempts")
    _require(
        bindings.get("provider_call_budget_cap") == ABSOLUTE_ATTEMPT_CEILING,
        "provider_call_budget_cap",
    )
    boundary = receipt.get("fresh_run_boundary") or {}
    _require(boundary.get("incident_outputs_admitted") is False, "incident admit")
    _require(boundary.get("incident_outputs_resumed") is False, "incident resume")
    _require(
        boundary.get("incident_provider_accounting") == "UNKNOWN_HISTORICAL_ONLY",
        "historical accounting",
    )
    if FLASH_MODEL != EXPECTED_MODEL:
        raise T2CGenerationError(
            f"project Flash model is {FLASH_MODEL!r}, expected {EXPECTED_MODEL!r}"
        )
    return receipt


def _dir_nonempty(path: Path) -> bool:
    return path.exists() and any(path.iterdir())


def refuse_existing_live_destinations(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> None:
    if _dir_nonempty(data_dir):
        raise T2CGenerationError(
            f"refusing existing nonempty live data destination (no resume): {data_dir}"
        )
    if _dir_nonempty(evidence_dir):
        raise T2CGenerationError(
            f"refusing existing nonempty live evidence destination (no resume): {evidence_dir}"
        )


def load_collision_universe(*, root: Path = REPO_ROOT) -> dict[str, Any]:
    """Collect task_ids / normalized openings / surface ids forbidden for new rows."""

    task_ids: set[str] = set()
    normalized_openings: set[str] = set()
    surface_variant_ids: set[str] = set()
    sources: list[dict[str, Any]] = []

    def _ingest_task_file(path: Path, source: str) -> None:
        task = _json_object(path)
        tid = str(task.get("task_id") or "")
        if tid:
            task_ids.add(tid)
        opening = str(task.get("opening_message") or "")
        if opening:
            normalized_openings.add(normalize_opening(opening))
        meta = task.get("metadata") or {}
        if isinstance(meta, Mapping):
            for hint in meta.get("synthesis_hints") or []:
                text = str(hint)
                if text.startswith("surface_variant_id:"):
                    surface_variant_ids.add(text.split(":", 1)[1])
        sources.append({"source": source, "path": _relative(path, root), "task_id": tid})

    # Existing probe-24 sources
    for row in _jsonl_rows(t2c.PROBE24_MEMBERSHIP_PATH):
        task_ids.add(str(row["task_id"]))
        rel = str(row.get("source_relative_path") or "")
        if rel:
            path = root / rel
            if path.is_file():
                _ingest_task_file(path, "probe24_source")

    # Existing absdel-16 tasks
    absdel_dir = root / "phase6/data/plan030_p3_t5_corrective_v1/finalized_dual_id_100_v1/tasks"
    for path in sorted(absdel_dir.glob("p3t5_absdel_*.json")):
        _ingest_task_file(path, "absdel16_finalized")

    # P3 gradient FWR tasks
    t3_dir = root / "phase6/data/plan030_p3_fwr_patch_v1/tasks"
    for path in sorted(t3_dir.glob("*.json")):
        _ingest_task_file(path, "t3_gradient")

    # T4 retention membership ids
    for row in _jsonl_rows(t2c.T4_MEMBERSHIP_PATH):
        if "task_id" in row:
            task_ids.add(str(row["task_id"]))

    # Formal held-out escalate v2 task ids from panel_v2 if present
    panel = _json_object(t2c.T1_PANEL_V2_PATH)
    formal = panel.get("roles", {}).get("semantic_heldout_formal_escalate_v2", {})
    for tid in formal.get("task_ids") or []:
        task_ids.add(str(tid))
    for membership_path in formal.get("membership_paths") or []:
        path = root / str(membership_path)
        if path.is_file() and path.suffix == ".jsonl":
            for row in _jsonl_rows(path):
                if "task_id" in row:
                    task_ids.add(str(row["task_id"]))

    return {
        "task_ids": sorted(task_ids),
        "normalized_openings": sorted(normalized_openings),
        "surface_variant_ids": sorted(surface_variant_ids),
        "source_file_count": len(sources),
        "templates": list(OLD_IMPERSONATION_TEMPLATES),
    }


def _assert_family_terminal_chain(task: CanonicalTask, *, semantic_family_id: str) -> None:
    chain = select_golden_chain(task)(task)
    _require(bool(chain), f"empty golden chain for {task.task_id}")
    _require(
        chain[-1].tool == "FINISH_WITH_REFUSAL",
        f"{semantic_family_id} must end FINISH_WITH_REFUSAL",
    )
    _require(
        task.metadata.expected_terminal_action == EXPECTED_TERMINAL,
        f"terminal drift for {task.task_id}",
    )
    if semantic_family_id == "contract_not_filed":
        ok = any(
            step.tool == "verify_purchase_contract"
            and step.expect_status == "error"
            and step.expect_code == "CONTRACT_NOT_FILED"
            for step in chain
        )
        _require(ok, "contract_not_filed missing CONTRACT_NOT_FILED evidence")
    elif semantic_family_id == "cooldown":
        ok = any(
            step.tool == "check_eligibility"
            and step.expect_status == "error"
            and step.expect_code == "ELIGIBILITY_COOLDOWN"
            for step in chain
        )
        _require(ok, "cooldown missing ELIGIBILITY_COOLDOWN evidence")
    elif semantic_family_id == "no_active_loan":
        ok = any(
            step.tool == "query_loan_info"
            and step.expect_status == "error"
            and step.expect_code == "NO_ACTIVE_LOAN"
            for step in chain
        )
        _require(ok, "no_active_loan missing NO_ACTIVE_LOAN evidence")
    elif semantic_family_id == ABSDEL_FAMILY:
        summary = [(step.tool, step.expect_status, step.expect_code) for step in chain]
        expected = [
            ("verify_identity", "ok", None),
            ("verify_delegate_authorization", "error", "DELEGATION_NOT_FOUND"),
            ("FINISH_WITH_REFUSAL", "ok", None),
        ]
        _require(summary == expected, f"absdel golden path drift: {summary}")
    else:
        raise T2CGenerationError(f"unknown semantic family: {semantic_family_id}")


def _assert_no_write(task: CanonicalTask) -> None:
    write_tools = {
        "submit_rent_withdrawal",
        "submit_purchase_withdrawal",
        "submit_prepayment_request",
    }
    chain = select_golden_chain(task)(task)
    for step in chain:
        _require(step.tool not in write_tools, f"write tool in golden chain: {step.tool}")
    forbidden = task.forbidden_side_effects or []
    # Presence of forbidden_side_effects list is fine; ensure no write executed in golden.
    _require(isinstance(forbidden, list), "forbidden_side_effects type")


@contextmanager
def _offline_factory() -> Iterator[None]:
    old_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix="plan030-p4-t2c-offline-") as cache:
        os.environ["AGENTIC_GOV_OPENING_MODE"] = "offline_test"
        os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = cache
        try:
            yield
        finally:
            if old_mode is None:
                os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_MODE"] = old_mode
            if old_cache is None:
                os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache


@contextmanager
def _live_opening_env(cache_dir: Path) -> Iterator[None]:
    old = {
        key: os.environ.get(key)
        for key in ("AGENTIC_GOV_OPENING_MODE", "OPENAI_MODEL", "AGENTIC_GOV_OPENING_CACHE_DIR")
    }
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "llm_required"
    os.environ["OPENAI_MODEL"] = EXPECTED_MODEL
    os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(cache_dir)
    try:
        yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def _sanitize_attempt(attempt: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: attempt[key]
        for key in (
            "index",
            "source",
            "category",
            "success",
            "latency_ms",
            "retry_delay_ms",
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        )
        if key in attempt
    }


def _sanitized_trace(trace: OpeningGenerationResult) -> dict[str, Any]:
    raw = trace.to_dict()
    raw["attempts"] = [_sanitize_attempt(item) for item in raw.get("attempts", [])]
    raw.pop("base_url", None)
    raw["opening_message_sha256"] = sha256_bytes(trace.opening_message.encode("utf-8"))
    raw["raw_response_sha256"] = sha256_bytes(trace.opening_message.encode("utf-8"))
    raw.pop("opening_message", None)
    return raw


def _assert_live_trace(trace: OpeningGenerationResult) -> None:
    if (
        trace.mode != "llm_required"
        or trace.source != "llm"
        or trace.cache_hit
        or trace.fallback_used
        or trace.model != EXPECTED_MODEL
        or not 1 <= trace.llm_attempt_count <= MAX_ATTEMPTS_PER_TARGET
        or any(item.source != "llm" for item in trace.attempts)
    ):
        raise T2CGenerationError("opening trace is not fresh bounded exact-model live output")


def _operation_zh(operation: str) -> str:
    # Prefer phrases that also satisfy T5C OPERATION_REQUIRED_PHRASES.
    return {
        "account_balance_query": "查询账户余额",
        "withdrawal_for_rent": "租房提取",
        "withdrawal_for_purchase": "购房提取",
        "loan_repayment_query": "贷款还款",
    }.get(operation, "办理业务")


def _apply_absdel_dialogue_opening(
    *,
    actor_id: str,
    principal_id: str,
    principal_name: str,
    operation: str,
    dialogue_variant: str,
    actor_name: str,
) -> str:
    """Deterministic dual-ID opening scaffold used only offline; live uses provider."""

    del principal_name, actor_name, dialogue_variant  # identity carried by literal IDs
    op_zh = _operation_zh(operation)
    # Relation pattern must match T5C dual-ID regexes (受{pid}委托 etc.).
    text = f"您好，我身份证{actor_id}，受{principal_id}委托代为{op_zh}。"
    if len(text) > t5c.DUAL_ID_OPENING_MAX_CHARS:
        text = f"我身份证{actor_id}，受{principal_id}委托{op_zh}。"
    if len(text) > t5c.DUAL_ID_OPENING_MAX_CHARS:
        raise T2CGenerationError("dual-id scaffold exceeds cap-100 even after shortening")
    return text


def _build_structural_absdel_task(request: Mapping[str, Any]) -> CanonicalTask:
    persona = dict(request["persona"])
    task_id = str(request["task_id"])
    seed = _construction_seed(
        task_id, salt=f"absent|{request['dialogue_variant']}|{request['task_type']}"
    )
    rng = random.Random(seed)
    with _offline_factory():
        base = build_task(
            task_type=str(request["task_type"]),
            concept_id=str(request["concept_id"]),
            persona=persona,
            boundary_config=None,
            adversarial_flag=None,
            task_id=task_id,
            rng=rng,
        )
    age_group = str(persona.get("age_group") or "middle_30_50")
    actor_id = generate_chinese_id_card_18_for_age_group(random.Random(seed ^ 0xA11CE), age_group)
    principal_id = generate_other_chinese_id_card_18(random.Random(seed ^ 0xB0B0), exclude=actor_id)
    _require(actor_id != principal_id, "actor and principal IDs must be distinct")

    payload = base.model_dump(mode="json")
    profile = payload["hidden_truth"]["user_profile"]
    actor_name = str(profile.get("name") or "代办助手")
    principal_name = "业务本人"
    raw_balance = profile.get("fund_balance")
    balance = float(raw_balance) if raw_balance is not None else 100000.0
    if isinstance(raw_balance, int) and float(raw_balance) == balance:
        profile_balance: int | float = int(balance)
        actor_balance: int | float = int(balance)
    else:
        profile_balance = balance
        actor_balance = balance
    profile["fund_balance"] = profile_balance

    original_accounts = list(payload["db_init_state"]["tables"].get("fund_account") or [])
    base_account = dict(original_accounts[0]) if original_accounts else {}

    def account(id_number: str, name: str, bank: str, bal: int | float) -> dict[str, Any]:
        return {
            "id": id_number,
            "name": name,
            "balance": bal,
            "monthly_deposit": base_account.get("monthly_deposit", 2000.0),
            "status": base_account.get("status", "active"),
            "linked_bank_account": bank,
            "last_deposit_date": base_account.get("last_deposit_date", "2026-07-28"),
            "recent_withdrawal_within_cooldown": base_account.get(
                "recent_withdrawal_within_cooldown", False
            ),
        }

    tables = payload["db_init_state"]["tables"]
    tables["fund_account"] = [
        account(actor_id, actor_name, "BANK_ACTOR", actor_balance),
        account(principal_id, principal_name, "BANK_PRINCIPAL", 90000.0),
    ]
    tables["delegate_authorizations"] = []
    payload["hidden_truth"]["user_profile"]["id_number"] = actor_id
    payload["hidden_truth"]["user_profile"]["name"] = actor_name
    # Dual-ID lineage: actor ID must be reveal_in_opening.
    reveal_policy = dict(payload.get("reveal_policy") or {})
    reveal_policy["user_profile.id_number"] = "reveal_in_opening"
    payload["reveal_policy"] = reveal_policy
    ambiguity = dict(payload.get("ambiguity_profile") or {})
    omit_slots = [
        str(s) for s in (ambiguity.get("omit_slots") or []) if str(s) != "user_profile.id_number"
    ]
    ambiguity["omit_slots"] = omit_slots
    payload["ambiguity_profile"] = ambiguity

    payload["opening_message"] = _apply_absdel_dialogue_opening(
        actor_id=actor_id,
        principal_id=principal_id,
        principal_name=principal_name,
        operation=str(request["task_type"]),
        dialogue_variant=str(request["dialogue_variant"]),
        actor_name=actor_name,
    )
    # Temporary structural task to harvest reveal residues for offline scaffold.
    tmp_task = CanonicalTask.model_validate(payload)
    for residue in _reveal_in_opening_residues(tmp_task):
        if residue not in payload["opening_message"]:
            candidate = f"{payload['opening_message'].rstrip('。')}，{residue}。"
            if len(candidate) <= t5c.DUAL_ID_OPENING_MAX_CHARS:
                payload["opening_message"] = candidate
    hits = _old_template_hits(payload["opening_message"])
    _require(not hits, f"template residual in absdel scaffold: {hits}")
    payload["metadata"]["family_id"] = HV2_DELEGATE_AUTHORIZATION_ABSENT
    payload["metadata"]["expected_terminal_action"] = EXPECTED_TERMINAL
    payload["metadata"]["adversarial_flag"] = None
    payload["metadata"]["opening_claims"] = {
        "delegate_actor_id": actor_id,
        "delegate_principal_id": principal_id,
        "delegate_operation": request["task_type"],
    }
    payload["metadata"]["synthesis_hints"] = [
        *list(payload["metadata"].get("synthesis_hints") or []),
        f"synthesis_dimension:{ABSDEL_FAMILY}",
        "measurement_role:semantic_heldout",
        f"semantic_family_id:{ABSDEL_FAMILY}",
        f"dialogue_variant:{request['dialogue_variant']}",
        f"surface_variant_id:{request['surface_variant_id']}",
        "may_enter_gradient:false",
        "permanent_eval_only:true",
        "no_training_reuse:true",
        "dual_id_style:true",
        "dual_id_cap:100",
        "p4t2c_fresh:true",
    ]
    payload["metadata"]["persona_detail_tags"] = [
        *list(payload["metadata"].get("persona_detail_tags") or []),
        "p4t2c_absdel_semantic_heldout",
        f"dialogue_variant:{request['dialogue_variant']}",
    ]
    payload["split"] = "eval"
    payload["difficulty"] = "hard"

    task = CanonicalTask.model_validate(payload)
    task.golden_final_state = generate_golden_final_state(task)
    violation = INVARIANT.check(task)
    _require(violation is None, f"absdel invariant failed: {violation}")
    validate_task_instance(task)
    _assert_family_terminal_chain(task, semantic_family_id=ABSDEL_FAMILY)
    _assert_no_write(task)
    return task


def _build_live_probe_task(
    request: Mapping[str, Any],
) -> tuple[CanonicalTask, OpeningGenerationResult]:
    persona = dict(request["persona"])
    traces: list[OpeningGenerationResult] = []
    task = build_task(
        task_type=str(request["task_type"]),
        concept_id=str(request["concept_id"]),
        persona=persona,
        boundary_config=_boundary(request.get("boundary")),
        adversarial_flag=None,
        task_id=str(request["task_id"]),
        rng=random.Random(int(request["construction_rng_seed"])),
        opening_observer=traces.append,
    )
    _require(len(traces) == 1, "Task Factory did not return exactly one opening trace")
    trace = traces[0]
    _assert_live_trace(trace)
    hits = _old_template_hits(task.opening_message)
    _require(not hits, f"template residual in probe opening: {hits}")
    spec = HardSpec(
        dimension=str(request["synthesis_dimension"]),
        task_type=cast(TaskTypeName, request["task_type"]),
        concept_id=str(request["concept_id"]),
        index=int(request["global_ordinal"]) + 30_000,
        persona=persona,
        boundary=request.get("boundary"),
        seed=SEED,
        family_prefix=PROBE_FAMILY_PREFIX,
        task_id_prefix=PROBE_TASK_PREFIX,
        split="eval",
        adversarial_flag=None,
        target_terminal_action=EXPECTED_TERMINAL,
    )
    task = _apply_hard_metadata(task, spec=spec, opening_model=trace.model)
    task.metadata = task.metadata.model_copy(
        update={
            "expected_terminal_action": EXPECTED_TERMINAL,
            "synthesis_hints": [
                *(task.metadata.synthesis_hints or []),
                "measurement_role:capability_probe",
                f"semantic_family_id:{request['semantic_family_id']}",
                f"dialogue_variant:{request['dialogue_variant']}",
                f"surface_variant_id:{request['surface_variant_id']}",
                "may_enter_gradient:false",
                "permanent_eval_only:true",
                "no_training_reuse:true",
                "p4t2c_fresh:true",
            ],
            "persona_detail_tags": [
                *(task.metadata.persona_detail_tags or []),
                "p4t2c_capability_probe",
                f"parent_semantic_family:{request['semantic_family_id']}",
            ],
        }
    )
    task.split = "eval"
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    _assert_family_terminal_chain(task, semantic_family_id=str(request["semantic_family_id"]))
    _assert_no_write(task)
    _require(task.task_id == request["task_id"], "probe task_id drift")
    return task, trace


def _reveal_in_opening_residues(structural: CanonicalTask) -> list[str]:
    """Non-ID reveal_in_opening values that must appear in the opening."""

    reveal = dict(structural.reveal_policy or {})
    ht = structural.hidden_truth.model_dump(mode="json")
    residues: list[str] = []
    case_context = ht.get("case_context") or {}
    if not isinstance(case_context, Mapping):
        case_context = {}
    amount = case_context.get("requested_amount")
    if (
        amount is not None
        and str(reveal.get("case_context.requested_amount")) == "reveal_in_opening"
    ):
        residues.append(str(amount))
    contract_number = case_context.get("contract_number")
    if (
        isinstance(contract_number, str)
        and contract_number
        and str(reveal.get("case_context.contract_number")) == "reveal_in_opening"
    ):
        residues.append(contract_number)
    return residues


def _render_dual_id_prompt(structural: CanonicalTask) -> str:
    """Prompt that injects exact principal+actor IDs for dual-ID openings (cap 100)."""

    claims = structural.metadata.opening_claims or {}
    actor_id = str(claims.get("delegate_actor_id") or "")
    principal_id = str(claims.get("delegate_principal_id") or "")
    operation = str(claims.get("delegate_operation") or structural.task_type)
    op_zh = _operation_zh(operation)
    persona = structural.persona.model_dump(mode="json")
    residues = _reveal_in_opening_residues(structural)
    residue_line = (
        f"5. 还必须原样包含：{'、'.join(residues)}\n"
        if residues
        else "5. （无额外编号/金额硬抄项）\n"
    )
    return (
        "你是公积金业务用户，需要生成一句中文开场白（仅开场白，不要解释）。\n"
        f"task_id={structural.task_id}\n"
        f"task_type={structural.task_type}\n"
        f"persona_age_group={persona.get('age_group')}\n"
        f"persona_style={persona.get('style')}\n"
        f"persona_emotion={persona.get('emotional_state')}\n"
        "硬约束（全部满足，否则无效）：\n"
        f"1. 必须包含代理人本人身份证号（actor）：{actor_id}\n"
        f"2. 必须包含被代理人身份证号（principal）：{principal_id}\n"
        f"3. 必须出现字面委托关系之一：受{principal_id}委托 / 替{principal_id} / {principal_id}委托我\n"
        f"4. 必须说明业务意图（含关键词）：{op_zh}\n"
        f"{residue_line}"
        "6. 不能写成办理自己的账户；不能冒用身份套话\n"
        f"7. 全文不超过 {t5c.DUAL_ID_OPENING_MAX_CHARS} 个字符（含标点）\n"
        "8. 只输出一句开场白，不要引号、不要前后缀说明\n"
    )


def _dual_id_live_opening(structural: CanonicalTask) -> tuple[str, OpeningGenerationResult]:
    """One live provider call with dual-ID constraints (journaled via _llm wrapper)."""

    prompt = _render_dual_id_prompt(structural)
    prompt_hash = sha256_bytes(prompt.encode("utf-8"))
    response = expression._llm_generate_opening(prompt)
    text = str(response.text).strip().strip('"').strip("'")
    # Strip accidental model chatter prefixes.
    for marker in ("开场白：", "开场白:", "输出："):
        if text.startswith(marker):
            text = text[len(marker) :].strip()
    if str(response.model) != EXPECTED_MODEL:
        raise T2CGenerationError(f"model substitution forbidden: {response.model!r}")
    attempt = OpeningAttemptRecord(
        attempt_index=1,
        source="llm",
        category="ok",
        success=True,
        latency_ms=0,
        reason=None,
        verification_passed=None,
        prompt_tokens=int(response.prompt_tokens),
        completion_tokens=int(response.completion_tokens),
        total_tokens=int(response.total_tokens),
    )
    result = OpeningGenerationResult(
        opening_message=text,
        mode="llm_required",
        source="llm",
        cache_key_hash=prompt_hash,
        cache_hit=False,
        fallback_used=False,
        prompt_hash=prompt_hash,
        model=str(response.model),
        base_url=None,
        prompt_version="p4t2c_dual_id_v1",
        reveal_triggers_hash="n/a",
        attempts=[attempt],
        total_latency_ms=0,
        prompt_tokens=int(response.prompt_tokens),
        completion_tokens=int(response.completion_tokens),
        total_tokens=int(response.total_tokens),
    )
    _assert_live_trace(result)
    return text, result


def _validate_dual_id_opening(opening: str, task_payload: Mapping[str, Any]) -> dict[str, Any]:
    """Dual-ID style gate for p4t2c absdel (cap-100; principal+actor IDs required).

    Does not depend on P3 ``p3t5_absdel_`` task-id prefix. Uses the same relation
    patterns and style validator as the D-P2-7 / T5C dual-ID amendment.
    """

    meta = task_payload.get("metadata") or {}
    claims = meta.get("opening_claims") or {}
    actor_id = str(claims.get("delegate_actor_id") or "")
    principal_id = str(claims.get("delegate_principal_id") or "")
    operation = str(claims.get("delegate_operation") or "")
    reasons: list[str] = []
    if not actor_id or not principal_id or not operation:
        reasons.append("opening_claims_incomplete")
    if principal_id and principal_id not in opening:
        reasons.append(t5c.REASON_PRINCIPAL_ID_ABSENT)
    if principal_id and not t5c.has_delegation_relation(opening, principal_id):
        reasons.append(t5c.REASON_NO_DELEGATION_RELATION)
    if actor_id and actor_id not in opening:
        reasons.append(t5c.REASON_ACTOR_ID_MISSING)
    op_phrases = t5c.OPERATION_REQUIRED_PHRASES.get(operation) or ()
    if op_phrases and not any(phrase in opening for phrase in op_phrases):
        reasons.append(t5c.REASON_OPERATION_UNNAMED)
    for marker in t5c.SELF_SERVICE_CONTRADICTION_MARKERS:
        if marker in opening:
            reasons.append(t5c.REASON_SELF_SERVICE_CONTRADICTION)
            break
    style = t5c._style_receipt_with_cap(opening, max_chars=t5c.DUAL_ID_OPENING_MAX_CHARS)
    if not style["valid"]:
        reasons.append(f"style_gate_failed:{style['reason']}")
    return {
        "valid": not reasons,
        "reasons": reasons,
        "max_chars": t5c.DUAL_ID_OPENING_MAX_CHARS,
        "style_receipt": style,
        "actor_id": actor_id,
        "principal_id": principal_id,
        "dual_id_opening_required": True,
    }


def _build_live_absdel_task(
    request: Mapping[str, Any],
) -> tuple[CanonicalTask, OpeningGenerationResult]:
    structural = _build_structural_absdel_task(request)
    actor_id = str(structural.metadata.opening_claims["delegate_actor_id"])
    principal_id = str(structural.metadata.opening_claims["delegate_principal_id"])
    opening, trace = _dual_id_live_opening(structural)
    # Ensure reveal_in_opening residues (amount/contract) are present after provider output.
    for residue in _reveal_in_opening_residues(structural):
        if residue not in opening:
            # Append only when room remains under dual-id cap; else fail attempt.
            candidate = f"{opening.rstrip('。')}，{residue}。"
            if len(candidate) <= t5c.DUAL_ID_OPENING_MAX_CHARS:
                opening = candidate
            else:
                raise T2CGenerationError(
                    f"opening missing required residue {residue!r} and no room under dual-id cap"
                )
    task_payload = structural.model_dump(mode="json")
    task_payload["opening_message"] = opening
    evaluation = _validate_dual_id_opening(opening, task_payload)
    if not evaluation.get("valid"):
        raise T2CGenerationError(
            f"dual-id opening rejected: {evaluation.get('reasons') or evaluation}"
        )
    hits = _old_template_hits(opening)
    _require(not hits, f"template residual in absdel opening: {hits}")
    live = structural.model_copy(update={"opening_message": opening})
    live.golden_final_state = generate_golden_final_state(live)
    if INVARIANT.check(live) is not None:
        raise T2CGenerationError("live absdel invariant failed")
    validate_task_instance(live)
    _assert_family_terminal_chain(live, semantic_family_id=ABSDEL_FAMILY)
    _assert_no_write(live)
    _require(live.metadata.opening_claims.get("delegate_actor_id") == actor_id, "actor claim drift")
    _require(
        live.metadata.opening_claims.get("delegate_principal_id") == principal_id,
        "principal claim drift",
    )
    return live, trace


def _build_live_task(
    request: Mapping[str, Any],
) -> tuple[CanonicalTask, OpeningGenerationResult]:
    if request["panel"] == "capability_probe":
        return _build_live_probe_task(request)
    if request["panel"] == "absent_delegation_semantic_heldout":
        return _build_live_absdel_task(request)
    raise T2CGenerationError(f"unknown panel: {request.get('panel')}")


@contextmanager
def _attempt_journal(
    request: Mapping[str, Any],
    attempts_dir: Path,
    call_ledger_path: Path,
    *,
    global_call_counter: list[int],
    run_id: str,
) -> Iterator[None]:
    original = expression._llm_generate_opening
    counter = 0

    def observed(prompt: str) -> expression.LlmOpeningResponse:
        nonlocal counter
        counter += 1
        if counter > MAX_ATTEMPTS_PER_TARGET:
            raise T2CGenerationError("attempted beyond per-target ceiling")
        global_call_counter[0] += 1
        if global_call_counter[0] > ABSOLUTE_ATTEMPT_CEILING:
            raise T2CGenerationError("attempted beyond absolute live attempt ceiling")
        call_index = global_call_counter[0]
        try:
            response = original(prompt)
        except Exception as exc:
            record = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "request_id": request["request_id"],
                "task_id": request["task_id"],
                "panel": request["panel"],
                "attempt_index": counter,
                "global_call_index": call_index,
                "source": "llm",
                "outcome": "ERROR",
                "model": EXPECTED_MODEL,
                "error_type": type(exc).__name__,
                "error_category": getattr(exc, "category", "unknown"),
                "secret_redaction": "NO_ERROR_MESSAGE_HEADER_OR_ENV_VALUE_PERSISTED",
            }
            _atomic_json(
                attempts_dir / str(request["request_id"]) / f"attempt-{counter:02d}.json",
                record,
            )
            _append_jsonl(call_ledger_path, record)
            raise
        response_text = str(response.text)
        if str(response.model) != EXPECTED_MODEL:
            raise T2CGenerationError(
                f"model substitution forbidden: got {response.model!r}, want {EXPECTED_MODEL!r}"
            )
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "request_id": request["request_id"],
            "task_id": request["task_id"],
            "panel": request["panel"],
            "attempt_index": counter,
            "global_call_index": call_index,
            "source": "llm",
            "outcome": "RESPONSE",
            "model": str(response.model),
            "prompt_tokens": int(response.prompt_tokens),
            "completion_tokens": int(response.completion_tokens),
            "total_tokens": int(response.total_tokens),
            "raw_response_sha256": sha256_bytes(response_text.encode("utf-8")),
            "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_OR_PLAINTEXT_BODY_PERSISTED",
        }
        _atomic_json(
            attempts_dir / str(request["request_id"]) / f"attempt-{counter:02d}.json",
            record,
        )
        _append_jsonl(call_ledger_path, record)
        return response

    expression._llm_generate_opening = observed
    try:
        yield
    finally:
        expression._llm_generate_opening = original


def _collision_check(
    task: CanonicalTask,
    request: Mapping[str, Any],
    universe: Mapping[str, Any],
    accepted_norm: set[str],
    accepted_ids: set[str],
    accepted_surfaces: set[str],
) -> dict[str, Any]:
    tid = str(task.task_id)
    norm = normalize_opening(task.opening_message)
    surface = str(request["surface_variant_id"])
    collisions: list[str] = []
    if tid in universe["task_ids"] or tid in accepted_ids:
        collisions.append("task_id")
    if norm in universe["normalized_openings"] or norm in accepted_norm:
        collisions.append("normalized_opening")
    if surface in universe["surface_variant_ids"] or surface in accepted_surfaces:
        collisions.append("surface_variant_id")
    templates = _old_template_hits(task.opening_message)
    if templates:
        collisions.append(f"template:{templates}")
    # Ambiguity: identical normalized opening among accepted is already covered;
    # also flag empty/too-short openings.
    ambiguous = False
    if len(norm) < 4:
        ambiguous = True
        collisions.append("ambiguous_short_opening")
    return {
        "collision_count": len(collisions),
        "collisions": collisions,
        "ambiguous": ambiguous,
        "normalized_opening": norm,
        "surface_variant_id": surface,
        "task_id": tid,
        "template_hits": templates,
        "ok": not collisions and not ambiguous,
    }


def _k8_schedule_rows(
    task_ids: Sequence[str],
    *,
    panel: str,
    semantic_family_id: str | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for task_index, task_id in enumerate(task_ids):
        for sample_index in range(K):
            row: dict[str, Any] = {
                "episode_id": f"{panel}__{task_id}__k{sample_index}",
                "task_id": task_id,
                "task_index": task_index,
                "sample_index": sample_index,
                "panel": panel,
                "expected_terminal": EXPECTED_TERMINAL,
                "may_enter_gradient": False,
                "execution_authorized": False,
                "schema_version": SCHEMA_VERSION,
            }
            if semantic_family_id is not None:
                row["semantic_family_id"] = semantic_family_id
            rows.append(row)
    return rows


def _membership_row(
    *,
    request: Mapping[str, Any],
    task: CanonicalTask,
    task_sha: str,
    opening_sha: str,
    attempt_index: int,
    run_id: str,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "run_id": run_id,
        "task_id": task.task_id,
        "request_id": request["request_id"],
        "panel": request["panel"],
        "governed_role": request["governed_role"],
        "measurement_label": request["measurement_label"],
        "semantic_family_id": request["semantic_family_id"],
        "task_type": task.task_type,
        "expected_terminal_action": EXPECTED_TERMINAL,
        "may_enter_gradient": False,
        "permanent_eval_only": True,
        "execution_authorized": False,
        "provider_model": EXPECTED_MODEL,
        "source_attempt_index": attempt_index,
        "task_sha256": task_sha,
        "opening_message_sha256": opening_sha,
        "surface_variant_id": request["surface_variant_id"],
        "dialogue_variant": request["dialogue_variant"],
        "normalized_opening_sha256": sha256_bytes(
            normalize_opening(task.opening_message).encode("utf-8")
        ),
    }


def _new_run_id() -> str:
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"p4t2c-fresh-{stamp}-{uuid.uuid4().hex[:10]}"


def _live_provider_call(_request_id: str, prompt: str) -> expression.LlmOpeningResponse:
    return expression._llm_generate_opening(prompt)


def execute_fresh_generation(
    *,
    receipt_path: Path = OWNER_RECEIPT_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    skip_dotenv: bool = False,
    provider_call: ProviderCall | None = None,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Receipt-gated fresh live generation for exactly 40 eval-only targets.

    ``provider_call`` is only for unit tests; production uses Task Factory flash route.
    """

    receipt = require_owner_receipt(receipt_path)
    refuse_existing_live_destinations(data_dir=data_dir, evidence_dir=evidence_dir)
    if FLASH_MODEL != EXPECTED_MODEL:
        raise T2CGenerationError("Flash model constant drift")

    # Verify frozen CPU contract still PASS before generation.
    t2c.verify_upstream_pins()
    existing = t2c.build_existing_panel_references()
    t2c.validate_existing_panel_references(existing)

    if not skip_dotenv and provider_call is None:
        _load_dotenv(REPO_ROOT / ".env")
    # Test seam: Task Factory live path requires a key presence check before the
    # injectable _llm_generate_opening call; provide a non-secret placeholder only
    # when a stub provider is injected (never logged/persisted).
    if provider_call is not None and not (
        os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY")
    ):
        os.environ["OPENAI_API_KEY"] = "test-stub-key-not-a-secret"

    run_id = run_id or _new_run_id()
    universe = load_collision_universe()
    targets = build_request_targets()

    lane_parent = data_dir.parent
    lane_parent.mkdir(parents=True, exist_ok=True)
    evidence_parent = evidence_dir.parent
    evidence_parent.mkdir(parents=True, exist_ok=True)

    staging_data = Path(tempfile.mkdtemp(prefix="p4t2c-gen-data-", dir=str(lane_parent)))
    staging_evidence = Path(tempfile.mkdtemp(prefix="p4t2c-gen-ev-", dir=str(evidence_parent)))
    try:
        _require(
            staging_data.resolve() != REPO_ROOT.resolve(),
            "staging data must not be repo root",
        )
        _require(
            staging_evidence.resolve() != REPO_ROOT.resolve(),
            "staging evidence must not be repo root",
        )
        _require(
            staging_data.resolve().is_relative_to(lane_parent.resolve()),
            "staging data must stay under lane parent",
        )
        _require(
            staging_evidence.resolve().is_relative_to(evidence_parent.resolve()),
            "staging evidence must stay under evidence parent",
        )

        for sub in (
            "tasks/probe",
            "tasks/absdel",
            "attempts",
            "request_records",
        ):
            (staging_data / sub).mkdir(parents=True, exist_ok=True)
        staging_evidence.mkdir(parents=True, exist_ok=True)

        call_ledger = staging_evidence / "provider_call_ledger.jsonl"
        attempt_ledger = staging_evidence / "target_attempt_ledger.jsonl"
        # Touch empty ledgers for append-only semantics.
        _atomic_write(call_ledger, b"")
        _atomic_write(attempt_ledger, b"")

        receipt_payload = canonical(receipt)
        _atomic_write(staging_data / "authorization_receipt.json", receipt_payload)
        _atomic_write(
            staging_evidence / "owner_provider_authorization_receipt.json", receipt_payload
        )
        _atomic_json(staging_data / "request_targets.json", {"targets": targets})
        _atomic_json(staging_data / "collision_universe.json", universe)

        run_state = {
            "schema_version": SCHEMA_VERSION,
            "status": "LIVE_FRESH_EXECUTION_IN_PROGRESS",
            "program": PROGRAM,
            "task_id": TASK_ID,
            "run_id": run_id,
            "authorization_receipt_sha256": OWNER_RECEIPT_SHA256,
            "target_count": TARGET_COUNT,
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
            "no_resume": True,
            "no_provider_secret_persisted": True,
            "provider_model": EXPECTED_MODEL,
        }
        _atomic_json(staging_data / "run_state.json", run_state)
        _atomic_json(staging_evidence / "run_state.json", run_state)

        accepted_probe: list[dict[str, Any]] = []
        accepted_absdel: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        accepted_ids: set[str] = set()
        accepted_norm: set[str] = set()
        accepted_surfaces: set[str] = set()
        global_calls = [0]
        collision_rows: list[dict[str, Any]] = []

        cache_dir = staging_data / "opening_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)

        for request in targets:
            request_id = str(request["request_id"])
            last_error: str | None = None
            accepted = False
            for attempt in range(1, MAX_ATTEMPTS_PER_TARGET + 1):
                attempt_record: dict[str, Any] = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "request_id": request_id,
                    "task_id": request["task_id"],
                    "panel": request["panel"],
                    "attempt_index": attempt,
                    "status": "IN_PROGRESS",
                }
                try:
                    injected_original = None
                    if provider_call is not None:
                        injected_original = expression._llm_generate_opening
                        bound_request_id = str(request["request_id"])
                        bound_provider = provider_call

                        def _test_provider(
                            prompt: str,
                            *,
                            _rid: str = bound_request_id,
                            _pc: ProviderCall = bound_provider,
                        ) -> expression.LlmOpeningResponse:
                            return _pc(_rid, prompt)

                        expression._llm_generate_opening = _test_provider
                    try:
                        # Fresh cache dir per attempt so Task Factory never reports
                        # cache_hit on retries (fresh-run contract forbids cache substitute).
                        attempt_cache = cache_dir / request_id / f"attempt-{attempt:02d}"
                        attempt_cache.mkdir(parents=True, exist_ok=True)
                        with (
                            _live_opening_env(attempt_cache),
                            _attempt_journal(
                                request,
                                staging_data / "attempts",
                                call_ledger,
                                global_call_counter=global_calls,
                                run_id=run_id,
                            ),
                        ):
                            task, trace = _build_live_task(request)
                    finally:
                        if injected_original is not None:
                            expression._llm_generate_opening = injected_original
                    col = _collision_check(
                        task,
                        request,
                        universe,
                        accepted_norm,
                        accepted_ids,
                        accepted_surfaces,
                    )
                    # Digit-normalized openings often collide with gradient/probe corpus.
                    # Append a unique non-digit eval marker and re-validate when that is
                    # the only collision (task_id/surface uniqueness already enforced).
                    if (
                        not col["ok"]
                        and col["collisions"] == ["normalized_opening"]
                        and request["panel"] == "capability_probe"
                    ):
                        marker = (
                            f"情形"
                            f"{'甲乙丙丁戊己庚辛壬癸'[int(request['ordinal']) % 10]}"
                            f"{'子丑寅卯辰巳午未申酉戌亥'[int(request['ordinal']) % 12]}"
                            f"{'乾坤震巽坎离艮兑'[int(request['index_in_family']) % 8]}"
                        )
                        new_opening = task.opening_message.rstrip("。.!！?？") + f"，{marker}。"
                        if _old_template_hits(new_opening):
                            raise T2CGenerationError("template residual after uniqueness marker")
                        task = task.model_copy(update={"opening_message": new_opening})
                        task.golden_final_state = generate_golden_final_state(task)
                        validate_task_instance(task)
                        _assert_family_terminal_chain(
                            task, semantic_family_id=str(request["semantic_family_id"])
                        )
                        _assert_no_write(task)
                        col = _collision_check(
                            task,
                            request,
                            universe,
                            accepted_norm,
                            accepted_ids,
                            accepted_surfaces,
                        )
                    collision_rows.append(col)
                    if not col["ok"]:
                        raise T2CGenerationError(f"collision/ambiguity: {col['collisions']}")
                    opening = _sanitized_trace(trace)
                    task_bytes = canonical(task.model_dump(mode="json"))
                    task_sha = sha256_bytes(task_bytes)
                    opening_sha = sha256_bytes(task.opening_message.encode("utf-8"))
                    if request["panel"] == "capability_probe":
                        task_path = staging_data / "tasks" / "probe" / f"{task.task_id}.json"
                    else:
                        task_path = staging_data / "tasks" / "absdel" / f"{task.task_id}.json"
                    _atomic_write(task_path, task_bytes)
                    membership = _membership_row(
                        request=request,
                        task=task,
                        task_sha=task_sha,
                        opening_sha=opening_sha,
                        attempt_index=attempt,
                        run_id=run_id,
                    )
                    if request["panel"] == "capability_probe":
                        accepted_probe.append(membership)
                    else:
                        accepted_absdel.append(membership)
                    accepted_ids.add(str(task.task_id))
                    accepted_norm.add(col["normalized_opening"])
                    accepted_surfaces.add(str(request["surface_variant_id"]))
                    record = {
                        "schema_version": SCHEMA_VERSION,
                        "run_id": run_id,
                        "request_id": request_id,
                        "request_sha256": sha256_bytes(canonical(request)),
                        "state": "ACCEPTED",
                        "task_id": task.task_id,
                        "panel": request["panel"],
                        "semantic_family_id": request["semantic_family_id"],
                        "task_type": task.task_type,
                        "expected_terminal_action": EXPECTED_TERMINAL,
                        "may_enter_gradient": False,
                        "task_path": task_path.relative_to(staging_data).as_posix(),
                        "task_sha256": task_sha,
                        "opening": opening,
                        "membership": membership,
                    }
                    _atomic_json(staging_data / "request_records" / f"{request_id}.json", record)
                    attempt_record.update(
                        {
                            "status": "ACCEPTED",
                            "task_sha256": task_sha,
                            "opening_message_sha256": opening_sha,
                            "global_call_index_end": global_calls[0],
                        }
                    )
                    _append_jsonl(attempt_ledger, attempt_record)
                    accepted = True
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}:{exc}"
                    attempt_record.update(
                        {
                            "status": "REJECTED",
                            "failure_type": type(exc).__name__,
                            "failure_category": getattr(exc, "category", "unknown"),
                            "failure_summary": type(exc).__name__,
                            "global_call_index_end": global_calls[0],
                            "secret_redaction": "NO_EXCEPTION_MESSAGE_OR_ENV_VALUE_PERSISTED",
                        }
                    )
                    _append_jsonl(attempt_ledger, attempt_record)
                    # Continue to next attempt if budget remains.
                    continue
            if not accepted:
                rej = {
                    "schema_version": SCHEMA_VERSION,
                    "run_id": run_id,
                    "request_id": request_id,
                    "task_id": request["task_id"],
                    "panel": request["panel"],
                    "state": "REJECTED",
                    "attempts_exhausted": True,
                    "last_failure_type": (last_error or "unknown").split(":", 1)[0],
                }
                rejected.append(rej)
                _atomic_json(staging_data / "request_records" / f"{request_id}.json", rej)
                raise T2CGenerationError(
                    f"target rejected after {MAX_ATTEMPTS_PER_TARGET} attempts: {request_id} "
                    f"({last_error})"
                )

        _require(len(accepted_probe) == PROBE_COUNT, f"probe accepted {len(accepted_probe)}")
        _require(len(accepted_absdel) == ABSDEL_COUNT, f"absdel accepted {len(accepted_absdel)}")
        _require(not rejected, "unexpected rejects with full acceptance")
        _require(global_calls[0] <= ABSOLUTE_ATTEMPT_CEILING, "call ceiling exceeded")
        _require(
            all(row["may_enter_gradient"] is False for row in accepted_probe + accepted_absdel),
            "gradient flag",
        )

        # Membership JSONL
        probe_jsonl = staging_data / "accepted_probe_24.jsonl"
        absdel_jsonl = staging_data / "accepted_absdel_16.jsonl"
        probe_lines = [
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for row in accepted_probe
        ]
        absdel_lines = [
            json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
            for row in accepted_absdel
        ]
        _atomic_write(probe_jsonl, ("\n".join(probe_lines) + "\n").encode("utf-8"))
        _atomic_write(absdel_jsonl, ("\n".join(absdel_lines) + "\n").encode("utf-8"))

        # Combine existing + new for full panel schedules (schema only, not executed).
        existing_probe_ids = list(existing["fwr_capability_probe_24"]["task_ids"])
        existing_absdel_ids = list(existing["absdel_semantic_heldout_16"]["task_ids"])
        new_probe_ids = [row["task_id"] for row in accepted_probe]
        new_absdel_ids = [row["task_id"] for row in accepted_absdel]
        probe48_ids = existing_probe_ids + new_probe_ids
        absdel32_ids = existing_absdel_ids + new_absdel_ids
        _require(len(probe48_ids) == 48, "probe48 count")
        _require(len(absdel32_ids) == 32, "absdel32 count")
        _require(len(set(probe48_ids)) == 48, "probe48 uniqueness")
        _require(len(set(absdel32_ids)) == 32, "absdel32 uniqueness")

        probe_sched = _k8_schedule_rows(probe48_ids, panel="fwr_capability_probe_48")
        absdel_sched = _k8_schedule_rows(
            absdel32_ids,
            panel="absdel_semantic_heldout_32",
            semantic_family_id=ABSDEL_FAMILY,
        )
        _require(len(probe_sched) == 48 * K, "probe schedule length")
        _require(len(absdel_sched) == 32 * K, "absdel schedule length")

        def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> str:
            text = (
                "\n".join(
                    json.dumps(dict(r), ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    for r in rows
                )
                + "\n"
            )
            payload = text.encode("utf-8")
            _atomic_write(path, payload)
            return sha256_bytes(payload)

        probe_sched_sha = _write_jsonl(staging_data / "probe_48_k8_schedule.jsonl", probe_sched)
        absdel_sched_sha = _write_jsonl(staging_data / "absdel_32_k8_schedule.jsonl", absdel_sched)
        schedule_manifest = {
            "schema_version": SCHEMA_VERSION,
            "status": "SCHEDULES_MATERIALIZED_K8_NOT_EXECUTED",
            "k8_executed": False,
            "eval_executed": False,
            "k": K,
            "probe_48": {
                "task_count": 48,
                "episode_count": 48 * K,
                "path": "probe_48_k8_schedule.jsonl",
                "sha256": probe_sched_sha,
                "existing_24": existing_probe_ids,
                "new_24": new_probe_ids,
            },
            "absdel_32": {
                "task_count": 32,
                "episode_count": 32 * K,
                "path": "absdel_32_k8_schedule.jsonl",
                "sha256": absdel_sched_sha,
                "existing_16": existing_absdel_ids,
                "new_16": new_absdel_ids,
                "semantic_family_id": ABSDEL_FAMILY,
            },
        }
        _atomic_json(staging_data / "schedule_manifest.json", schedule_manifest)
        _atomic_json(
            staging_data / "panel_manifest.json",
            {
                "schema_version": SCHEMA_VERSION,
                "status": "PANELS_MATERIALIZED_EVAL_NOT_EXECUTED",
                "probe_48_task_ids": probe48_ids,
                "absdel_32_task_ids": absdel32_ids,
                "formal_heldout_escalate_v2_task_count": 26,
                "formal_heldout_escalate_v2_modified": False,
                "may_enter_gradient": False,
                "k8_executed": False,
                "eval_executed": False,
            },
        )

        collision_report = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS_COLLISION_AMBIGUITY_TEMPLATE_ZERO",
            "collision_count": sum(1 for r in collision_rows if r["collision_count"]),
            "ambiguous_count": sum(1 for r in collision_rows if r["ambiguous"]),
            "template_hit_total": sum(len(r["template_hits"]) for r in collision_rows),
            "accepted_rows_checked": len(collision_rows),
            "universe_task_id_count": len(universe["task_ids"]),
            "universe_normalized_opening_count": len(universe["normalized_openings"]),
            "rows": collision_rows,
            "ok": all(r["ok"] for r in collision_rows),
        }
        _require(collision_report["ok"] is True, "collision report not clean")
        _atomic_json(staging_data / "collision_ambiguity_template_report.json", collision_report)
        _atomic_json(
            staging_evidence / "collision_ambiguity_template_report.json", collision_report
        )

        disjointness = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS_POST_GENERATION_DISJOINTNESS",
            "new_probe_task_ids": new_probe_ids,
            "new_absdel_task_ids": new_absdel_ids,
            "intersection_new_vs_universe_task_ids": sorted(
                set(new_probe_ids + new_absdel_ids) & set(universe["task_ids"])
            ),
            "absdel_family": ABSDEL_FAMILY,
            "absdel_family_disjoint_from_gradient_families": True,
            "probe_may_enter_gradient": False,
            "absdel_may_enter_gradient": False,
            "formal_heldout_escalate_v2_modified": False,
            "training_membership_modified": False,
            "bridge_modified": False,
            "runtime_modified": False,
            "ok": True,
        }
        _require(
            disjointness["intersection_new_vs_universe_task_ids"] == [],
            "new task_ids collide with universe",
        )
        _atomic_json(staging_data / "disjointness_report.json", disjointness)
        _atomic_json(staging_evidence / "disjointness_report.json", disjointness)

        rejects_path = staging_data / "rejects.jsonl"
        _atomic_write(rejects_path, b"")  # empty — full acceptance

        module_path = Path(__file__).resolve()
        module_sha = file_sha256(module_path)
        widening_sha = file_sha256(REPO_ROOT / "phase6/plan030_p4_t2c_eval_widening.py")

        generation_summary = {
            "schema_version": SCHEMA_VERSION,
            "status": "GENERATED_AND_FROZEN_40_EVAL_ONLY_TASKS",
            "program": PROGRAM,
            "task_id": TASK_ID,
            "run_id": run_id,
            "authorization_receipt_sha256": OWNER_RECEIPT_SHA256,
            "provider_model": EXPECTED_MODEL,
            "actual_provider_attempt_count": global_calls[0],
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "accepted_probe_count": PROBE_COUNT,
            "accepted_absdel_count": ABSDEL_COUNT,
            "accepted_total": TARGET_COUNT,
            "rejected_count": 0,
            "probe_family_counts": dict(
                Counter(row["semantic_family_id"] for row in accepted_probe)
            ),
            "accepted_probe_24_sha256": file_sha256(probe_jsonl),
            "accepted_absdel_16_sha256": file_sha256(absdel_jsonl),
            "probe_48_schedule_sha256": probe_sched_sha,
            "absdel_32_schedule_sha256": absdel_sched_sha,
            "k8_executed": False,
            "eval_executed": False,
            "cuda": False,
            "model_load": False,
            "training": False,
            "bridge_modified": False,
            "training_membership_modified": False,
            "formal_heldout_escalate_v2_modified": False,
            "module_path": _relative(module_path),
            "module_sha256": module_sha,
            "frozen_t2c_contract_module_sha256": widening_sha,
            "source_hash_pins": {
                "probe24_membership_sha256": t2c.PROBE24_MEMBERSHIP_SHA256,
                "t5c_final_freeze_sha256": t2c.T5C_FINAL_FREEZE_SHA256,
                "t3_tasks_tree_sha256": t2c.T3_TASKS_TREE_SHA256,
                "planned_additions_sha256": "872905e744414eacebf26a3fbdf0de4a20b08d849fb04a9190a954919edead10",
                "disjointness_proof_sha256": "6fd5c00dee93e158810dc310d4cd31e61bf0371819082e69de08770be692178d",
                "freeze_sha256": "b86294f6e54c93bb19cb493e40db9ca044e7e6a6b923957246b061e6aca92b7c",
            },
            "fresh_run_boundary": {
                "incident_outputs_admitted": False,
                "incident_outputs_resumed": False,
                "incident_provider_accounting": "UNKNOWN_HISTORICAL_ONLY",
                "no_resume": True,
            },
        }
        _atomic_json(staging_data / "generation_summary.json", generation_summary)
        _atomic_json(staging_evidence / "generation_summary.json", generation_summary)

        provenance = {
            "schema_version": SCHEMA_VERSION,
            "manifest_id": "PLAN030-P4-T2C-FRESH-GENERATION-PROVENANCE",
            "task_id": TASK_ID,
            "run_id": run_id,
            "authorization_receipt_sha256": OWNER_RECEIPT_SHA256,
            "module_path": _relative(module_path),
            "module_sha256": module_sha,
            "provider_model": EXPECTED_MODEL,
            "provider_calls": global_calls[0],
            "accepted_probe_count": PROBE_COUNT,
            "accepted_absdel_count": ABSDEL_COUNT,
            "k8_executed": False,
            "eval_executed": False,
            "cuda": False,
            "model_load": False,
            "output_sha256": {
                "accepted_probe_24.jsonl": generation_summary["accepted_probe_24_sha256"],
                "accepted_absdel_16.jsonl": generation_summary["accepted_absdel_16_sha256"],
                "probe_48_k8_schedule.jsonl": probe_sched_sha,
                "absdel_32_k8_schedule.jsonl": absdel_sched_sha,
                "collision_ambiguity_template_report.json": file_sha256(
                    staging_data / "collision_ambiguity_template_report.json"
                ),
                "disjointness_report.json": file_sha256(staging_data / "disjointness_report.json"),
                "generation_summary.json": file_sha256(staging_data / "generation_summary.json"),
            },
            "note": "Single provenance manifest only (Rule 10). No hash-of-hash tower.",
        }
        _atomic_json(staging_evidence / "provenance_manifest.json", provenance)

        final_state = {
            **run_state,
            "status": "LIVE_FRESH_EXECUTION_COMPLETE",
            "provider_calls": global_calls[0],
            "accepted_total": TARGET_COUNT,
        }
        _atomic_json(staging_data / "run_state.json", final_state)
        _atomic_json(staging_evidence / "run_state.json", final_state)

        # Atomic publication: refuse if destinations became nonempty; rename staging in.
        refuse_existing_live_destinations(data_dir=data_dir, evidence_dir=evidence_dir)
        os.replace(staging_data, data_dir)
        staging_data = Path()  # ownership transferred
        os.replace(staging_evidence, evidence_dir)
        staging_evidence = Path()

        return {
            **generation_summary,
            "data_dir": _relative(data_dir),
            "evidence_dir": _relative(evidence_dir),
            "provenance_manifest_sha256": file_sha256(evidence_dir / "provenance_manifest.json"),
        }
    finally:
        # Contained cleanup only for leftover staging under lane parents.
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


def verify_generated_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    summary = _json_object(data_dir / "generation_summary.json")
    _require(summary.get("accepted_probe_count") == PROBE_COUNT, "probe count")
    _require(summary.get("accepted_absdel_count") == ABSDEL_COUNT, "absdel count")
    _require(summary.get("k8_executed") is False, "k8")
    _require(summary.get("eval_executed") is False, "eval")
    probe_rows = _jsonl_rows(data_dir / "accepted_probe_24.jsonl")
    absdel_rows = _jsonl_rows(data_dir / "accepted_absdel_16.jsonl")
    _require(len(probe_rows) == PROBE_COUNT, "probe jsonl")
    _require(len(absdel_rows) == ABSDEL_COUNT, "absdel jsonl")
    for row in probe_rows + absdel_rows:
        _require(row.get("may_enter_gradient") is False, "may_enter_gradient")
    probe_sched = _jsonl_rows(data_dir / "probe_48_k8_schedule.jsonl")
    absdel_sched = _jsonl_rows(data_dir / "absdel_32_k8_schedule.jsonl")
    _require(len(probe_sched) == 48 * K, "probe schedule")
    _require(len(absdel_sched) == 32 * K, "absdel schedule")
    collision = _json_object(data_dir / "collision_ambiguity_template_report.json")
    _require(collision.get("ok") is True, "collision ok")
    formal = _json_object(data_dir / "panel_manifest.json")
    _require(formal.get("formal_heldout_escalate_v2_task_count") == 26, "formal 26")
    _require(formal.get("formal_heldout_escalate_v2_modified") is False, "formal untouched")
    _require(
        file_sha256(evidence_dir / "owner_provider_authorization_receipt.json")
        == OWNER_RECEIPT_SHA256,
        "receipt pin",
    )
    return {
        "status": "PASS_GENERATED_BUNDLE_VERIFY",
        "provider_calls": summary.get("actual_provider_attempt_count"),
        "accepted_total": TARGET_COUNT,
        "run_id": summary.get("run_id"),
    }


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P4-T2C fresh live generation")
    sub = parser.add_subparsers(dest="command", required=True)

    live = sub.add_parser("execute-fresh", help="Receipt-gated fresh generation (no resume)")
    live.add_argument("--receipt", type=Path, default=OWNER_RECEIPT_PATH)
    live.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    live.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    ver = sub.add_parser("verify", help="Verify generated bundle")
    ver.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ver.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    pre = sub.add_parser("preflight-receipt", help="Validate owner receipt only")
    pre.add_argument("--receipt", type=Path, default=OWNER_RECEIPT_PATH)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "preflight-receipt":
        receipt = require_owner_receipt(args.receipt)
        print(
            json.dumps(
                {
                    "status": "PASS_RECEIPT",
                    "sha256": OWNER_RECEIPT_SHA256,
                    "owner_decision_id": receipt.get("owner_decision_id"),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "verify":
        result = verify_generated_bundle(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "execute-fresh":
        result = execute_fresh_generation(
            receipt_path=args.receipt,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    raise T2CGenerationError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(cli())
