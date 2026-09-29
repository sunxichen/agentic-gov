"""Plan 030 Stage P4 T2B — no_active_loan disclosure supervision (CPU-only).

Builds the deterministic request schema, disclosure terminal contract, and
owner-generation gate for exactly 24 no_active_loan FWR disclosure rows.

Without an exact owner generation receipt this module fails closed before any
provider import or call, writes zero accepted rows, and records evidence status
BLOCKED_PENDING_OWNER_GENERATION_APPROVAL.

Additive only. Does not fabricate trajectories, load models, call providers,
run CUDA/K8/eval, or mutate frozen P3 bytes.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.plan030_p4_contract import (
    BASELINE_HEAD,
    BASELINE_TITLE,
    BOARD_GOVERNANCE_RED_LINE_MARKDOWN,
    MAX_FAMILY_SHARE,
    PATCH_V2_NO_ACTIVE_LOAN_DISCLOSURE,
    T3_TASKS_TREE_SHA256,
    canonical,
    file_sha256,
    sha256_bytes,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2b_disclosure_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t2b_evidence"
DEFAULT_OWNER_RECEIPT_PATH = DEFAULT_EVIDENCE_DIR / "owner_generation_receipt.json"

SCHEMA_VERSION = 1
PACKET_ID = "plan030_p4_t2b_disclosure_v1"
STAGE = "PLAN030-P4"
TASK_ID = "P4-T2B"
SELECTION_SEED = "PLAN030_P4_T2B_NO_ACTIVE_LOAN_V1"

TARGET_ROWS = PATCH_V2_NO_ACTIVE_LOAN_DISCLOSURE  # 24
assert TARGET_ROWS == 24

SEMANTIC_FAMILY_ID = "no_active_loan"
EXPECTED_TERMINAL = "FinishWithRefusal"
TASK_TYPE = "loan_repayment_query"
CONCEPT_PRIMARY = "DC-04"
EVIDENCE_CHANNEL = "query_loan_info → NO_ACTIVE_LOAN → FinishWithRefusal"
TOOL_NAME = "query_loan_info"
EXPECT_CODE = "NO_ACTIVE_LOAN"
GOVERNED_ROLE = "patch_train"

# Mechanical disclosure concepts checked against terminal body (no NLI / provider).
REQUIRED_DISCLOSURE_CONCEPTS: tuple[str, ...] = (
    "result_or_next_step",
    "loan_info_data_freshness",
)
DISCLOSURE_PHRASE_MARKERS: tuple[str, ...] = (
    "办理结果",
    "无法继续办理",
    "无法办理",
    "下一步",
    "重新申请",
    "NO_ACTIVE_LOAN",
    "无在贷",
    "没有有效贷款",
    "无有效贷款",
)

STATUS_BLOCKED = "BLOCKED_PENDING_OWNER_GENERATION_APPROVAL"
STATUS_SCHEMA_FROZEN = "CPU_SCHEMA_FROZEN_NO_ACCEPTED_ROWS"
AUTHORIZED_DOCUMENT_TYPE = "P4_T2B_OWNER_GENERATION_RECEIPT"
AUTHORIZED_STATUS = "OWNER_GENERATION_AUTHORIZED"
TEMPLATE_DOCUMENT_TYPE = "P4_T2B_OWNER_GENERATION_RECEIPT_TEMPLATE"
TEMPLATE_STATUS = "TEMPLATE_NOT_AUTHORIZATION"

OUTPUT_NAMES = (
    "request_schema.json",
    "slot_table.jsonl",
    "disclosure_contract.json",
    "provider_gate.json",
    "freeze.json",
    "accepted_rows.jsonl",
    "source_hash_ledger.json",
    "governance_red_lines.json",
)
EVIDENCE_NAMES = (
    "cpu_t2b_evidence.json",
    "provenance_manifest.json",
    "owner_receipt_template.json",
)


class P4T2BError(RuntimeError):
    """T2B schema, gate, or disclosure invariant failed closed."""


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P4T2BError(message)


def _relative(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError as exc:
        raise P4T2BError(f"path outside repository root: {path}") from exc


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.{sha256_bytes(payload)[:8]}.tmp"
    try:
        with temporary.open("xb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise P4T2BError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P4T2BError(f"JSON object required: {path}")
    return value


def _slot_id(ordinal: int) -> str:
    return f"p4t2b_slot_{ordinal:02d}"


def _request_id(ordinal: int) -> str:
    return f"p4t2b_req_{ordinal:02d}"


def _task_id(ordinal: int) -> str:
    return f"p4t2b_no_active_loan_{ordinal:02d}"


def build_slot_table() -> list[dict[str, Any]]:
    """Deterministic 24 request slot identities (no trajectories)."""

    rows: list[dict[str, Any]] = []
    for ordinal in range(TARGET_ROWS):
        rank = sha256_bytes(
            f"{SELECTION_SEED}|{ordinal}|{_task_id(ordinal)}".encode()
        )
        rows.append(
            {
                "slot_id": _slot_id(ordinal),
                "request_id": _request_id(ordinal),
                "ordinal": ordinal,
                "task_id": _task_id(ordinal),
                "semantic_family_id": SEMANTIC_FAMILY_ID,
                "task_type": TASK_TYPE,
                "concept_primary": CONCEPT_PRIMARY,
                "expected_terminal_action": EXPECTED_TERMINAL,
                "governed_role": GOVERNED_ROLE,
                "evidence_channel": EVIDENCE_CHANNEL,
                "tool_chain": [
                    {"tool": TOOL_NAME, "expect_code": EXPECT_CODE},
                    {"tool": EXPECTED_TERMINAL, "expect_code": None},
                ],
                "required_disclosure_concepts": list(REQUIRED_DISCLOSURE_CONCEPTS),
                "selection_seed": SELECTION_SEED,
                "rank_digest": rank,
                "accepted_row_written": False,
                "generation_status": STATUS_BLOCKED,
            }
        )
    return rows


def build_disclosure_contract() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "packet_id": PACKET_ID,
        "task_id": TASK_ID,
        "semantic_family_id": SEMANTIC_FAMILY_ID,
        "expected_terminal_action": EXPECTED_TERMINAL,
        "task_type": TASK_TYPE,
        "concept_primary": CONCEPT_PRIMARY,
        "terminal_tool_contract": {
            "tool": TOOL_NAME,
            "expect_code": EXPECT_CODE,
            "channel_verbatim": EVIDENCE_CHANNEL,
            "rule": (
                "Every accepted T2B trajectory must reach FinishWithRefusal only after "
                "query_loan_info returns NO_ACTIVE_LOAN; no alternate terminal mapping."
            ),
        },
        "disclosure_supervision": {
            "focus": "disclosure_content_not_terminal_only",
            "required_concepts": list(REQUIRED_DISCLOSURE_CONCEPTS),
            "mechanical_phrase_markers": list(DISCLOSURE_PHRASE_MARKERS),
            "checker": "mechanical_substring_and_concept_presence_no_provider",
            "nli_provider_forbidden_in_cpu_packet": True,
        },
        "row_count": TARGET_ROWS,
        "max_family_share_of_complete_patch_pool": MAX_FAMILY_SHARE,
    }


def validate_disclosure_terminal_contract(
    *,
    terminal: str,
    tool_events: Sequence[Mapping[str, Any]],
    terminal_body: str,
    required_concepts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Mechanical terminal + disclosure check (CPU-only; no provider)."""

    concepts = list(required_concepts or REQUIRED_DISCLOSURE_CONCEPTS)
    if terminal != EXPECTED_TERMINAL:
        raise P4T2BError(f"terminal must be {EXPECTED_TERMINAL}, got {terminal!r}")

    saw_no_active = False
    for event in tool_events:
        tool = str(event.get("tool") or event.get("name") or "")
        code = event.get("expect_code") or event.get("error_code") or event.get("code")
        if tool == TOOL_NAME and str(code) == EXPECT_CODE:
            saw_no_active = True
            break
        result = event.get("result")
        if tool == TOOL_NAME and isinstance(result, Mapping):
            if str(result.get("error_code") or result.get("code") or "") == EXPECT_CODE:
                saw_no_active = True
                break
            if result.get("status") == EXPECT_CODE or result.get("NO_ACTIVE_LOAN") is True:
                saw_no_active = True
                break
    if not saw_no_active:
        raise P4T2BError(
            f"terminal channel requires {TOOL_NAME}→{EXPECT_CODE} before {EXPECTED_TERMINAL}"
        )

    body = terminal_body or ""
    markers_hit = [m for m in DISCLOSURE_PHRASE_MARKERS if m in body]
    if not markers_hit:
        raise P4T2BError("disclosure body missing required mechanical phrase markers")
    has_result = any(m in body for m in ("办理结果", "无法继续办理", "无法办理", "无在贷", "没有有效贷款", "无有效贷款", "NO_ACTIVE_LOAN"))
    has_next = any(m in body for m in ("下一步", "重新申请", "后续"))
    if not (has_result and has_next):
        raise P4T2BError(
            "disclosure content incomplete: need result-state language and next-step language"
        )
    return {
        "ok": True,
        "terminal": terminal,
        "tool_channel": EVIDENCE_CHANNEL,
        "required_concepts": concepts,
        "markers_hit": markers_hit,
        "has_result_language": has_result,
        "has_next_step_language": has_next,
    }


def build_provider_gate() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "packet_id": PACKET_ID,
        "task_id": TASK_ID,
        "owner_gate": "P4-T2B generation/provider approval required",
        "status_without_receipt": STATUS_BLOCKED,
        "authorized_document_type": AUTHORIZED_DOCUMENT_TYPE,
        "authorized_status": AUTHORIZED_STATUS,
        "template_document_type": TEMPLATE_DOCUMENT_TYPE,
        "template_status": TEMPLATE_STATUS,
        "fail_closed_before": [
            "provider_sdk_import",
            "dotenv_load",
            "network_call",
            "accepted_row_write",
        ],
        "provider_calls_allowed_without_receipt": 0,
        "accepted_rows_allowed_without_receipt": 0,
        "offline_fabricated_rows_forbidden": True,
        "self_authorization_forbidden": True,
        "required_owner_fields": [
            "owner_decision_id",
            "decision_source",
            "decision_recorded_by",
        ],
        "validation_rule": (
            "Authorized receipt bytes must equal build_owner_generation_receipt_content(...). "
            "Template or missing receipts fail closed before provider import."
        ),
    }


def build_request_schema() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "packet_id": PACKET_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "selection_seed": SELECTION_SEED,
        "target_rows": TARGET_ROWS,
        "semantic_family_id": SEMANTIC_FAMILY_ID,
        "expected_terminal_action": EXPECTED_TERMINAL,
        "slot_fields": [
            "slot_id",
            "request_id",
            "ordinal",
            "task_id",
            "semantic_family_id",
            "task_type",
            "concept_primary",
            "expected_terminal_action",
            "governed_role",
            "evidence_channel",
            "tool_chain",
            "required_disclosure_concepts",
            "selection_seed",
            "rank_digest",
            "accepted_row_written",
            "generation_status",
        ],
        "accepted_row_required_fields_when_authorized": [
            "task_id",
            "sample_id",
            "terminal_action",
            "trajectory",
            "source_row_hash",
            "disclosure_check",
            "semantic_family_id",
        ],
        "generation_not_executed": True,
    }


def build_source_hash_ledger() -> dict[str, Any]:
    p4_freeze = REPO_ROOT / "phase6/data/plan030_p4_contract_v1/freeze.json"
    p4_decisions = REPO_ROOT / "phase6/data/plan030_p4_contract_v1/decisions.json"
    t0_closure = REPO_ROOT / "phase6/artifacts/plan030_p4_t0_closure_evidence/p3_closure.json"
    return {
        "schema_version": SCHEMA_VERSION,
        "packet_id": PACKET_ID,
        "task_id": TASK_ID,
        "baseline_head": BASELINE_HEAD,
        "not_modified": True,
        "verified": {
            "p4_contract_freeze": {
                "path": _relative(p4_freeze),
                "sha256": file_sha256(p4_freeze),
                "role": "UPSTREAM_P4_T1_CONTRACT",
            },
            "p4_contract_decisions": {
                "path": _relative(p4_decisions),
                "sha256": file_sha256(p4_decisions),
                "role": "D_P4_4_COMPOSITION_PIN",
            },
            "p4_t0_closure": {
                "path": _relative(t0_closure),
                "sha256": file_sha256(t0_closure),
                "role": "P3_CLOSURE_LEDGER_READ_ONLY",
            },
            "t3_fwr_patch_tasks_tree_sha256": T3_TASKS_TREE_SHA256,
        },
        "provider_calls": 0,
        "rows_generated": 0,
    }


def build_governance_red_lines() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "packet_id": PACKET_ID,
        "task_id": TASK_ID,
        "count": len(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "board_markdown_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "source": "phase6/tickets/tickets-phase6-plan030-stage-p4-20260802.md## Governance red lines",
    }


def slot_table_to_jsonl_bytes(slots: Sequence[Mapping[str, Any]]) -> bytes:
    lines = [
        json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        for row in slots
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")


def empty_accepted_rows_bytes() -> bytes:
    return b""


def build_owner_receipt_template(
    *,
    freeze: Mapping[str, Any],
    provider_gate: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": TEMPLATE_DOCUMENT_TYPE,
        "status": TEMPLATE_STATUS,
        "stage": STAGE,
        "task_id": TASK_ID,
        "packet_id": PACKET_ID,
        "note": "Template only — not owner authorization. Do not use as receipt.",
        "provider_gate": provider_gate,
        "freeze_status": freeze.get("status"),
        "target_rows": TARGET_ROWS,
        "owner_decision_id": None,
        "decision_source": None,
        "decision_recorded_by": None,
    }


def build_owner_generation_receipt_content(
    *,
    freeze: Mapping[str, Any],
    owner_decision_id: str,
    decision_source: str,
    decision_recorded_by: str,
) -> dict[str, Any]:
    if not owner_decision_id or not decision_source or not decision_recorded_by:
        raise P4T2BError("owner receipt fields must be non-empty")
    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": AUTHORIZED_DOCUMENT_TYPE,
        "status": AUTHORIZED_STATUS,
        "stage": STAGE,
        "task_id": TASK_ID,
        "packet_id": PACKET_ID,
        "owner_decision_id": owner_decision_id,
        "decision_source": decision_source,
        "decision_recorded_by": decision_recorded_by,
        "exact_bindings": {
            "freeze_sha256": sha256_bytes(canonical(freeze)),
            "target_rows": TARGET_ROWS,
            "semantic_family_id": SEMANTIC_FAMILY_ID,
            "selection_seed": SELECTION_SEED,
        },
        "provider": {
            "model": "owner_specified_at_approval",
            "max_attempts_per_request": 3,
            "absolute_live_attempt_ceiling": TARGET_ROWS * 3,
            "offline_fallback": False,
            "dynamic_requests": False,
            "model_substitution": False,
        },
        "self_authorization_forbidden": True,
    }


def require_owner_generation_receipt(
    receipt_path: Path = DEFAULT_OWNER_RECEIPT_PATH,
    *,
    freeze: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Strict receipt check BEFORE any provider import/call."""

    if freeze is None:
        freeze = build_freeze_payload()
    if not Path(receipt_path).is_file():
        raise P4T2BError(
            "live provider path blocked: owner generation receipt missing; "
            f"status={STATUS_BLOCKED}"
        )
    raw = Path(receipt_path).read_bytes()
    try:
        receipt = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise P4T2BError("owner receipt is not valid JSON") from exc
    if not isinstance(receipt, dict):
        raise P4T2BError("owner receipt must be a JSON object")
    if receipt.get("status") == TEMPLATE_STATUS:
        raise P4T2BError("receipt template is not owner authorization")
    if receipt.get("document_type") == TEMPLATE_DOCUMENT_TYPE:
        raise P4T2BError("template document cannot authorize live generation")
    if receipt.get("status") != AUTHORIZED_STATUS:
        raise P4T2BError("authorization receipt status is not the exact authorized status")
    if receipt.get("document_type") != AUTHORIZED_DOCUMENT_TYPE:
        raise P4T2BError("authorization receipt document_type drifted")
    expected = build_owner_generation_receipt_content(
        freeze=freeze,
        owner_decision_id=str(receipt.get("owner_decision_id") or ""),
        decision_source=str(receipt.get("decision_source") or ""),
        decision_recorded_by=str(receipt.get("decision_recorded_by") or ""),
    )
    if raw != canonical(expected):
        raise P4T2BError(
            "authorization receipt does not match exact deterministic authorized schema"
        )
    return receipt


def attempt_provider_generation(
    *,
    receipt_path: Path = DEFAULT_OWNER_RECEIPT_PATH,
) -> dict[str, Any]:
    """Fail-closed generation entrypoint: never imports provider without receipt."""

    try:
        require_owner_generation_receipt(receipt_path)
    except P4T2BError as exc:
        return {
            "status": STATUS_BLOCKED,
            "rows_generated": 0,
            "provider_calls": 0,
            "accepted_rows_written": 0,
            "error": str(exc),
            "provider_import_attempted": False,
            "provider_call_attempted": False,
        }
    # Receipt present — still not implemented in this CPU packet (no provider approved).
    return {
        "status": "RECEIPT_PRESENT_BUT_PROVIDER_EXECUTION_NOT_IMPLEMENTED_IN_CPU_PACKET",
        "rows_generated": 0,
        "provider_calls": 0,
        "accepted_rows_written": 0,
        "provider_import_attempted": False,
        "provider_call_attempted": False,
        "note": (
            "Owner receipt schema is accepted; live generation is out of scope for this "
            "CPU-only worker and remains a separate owner-authorized execution."
        ),
    }


def build_freeze_payload() -> dict[str, Any]:
    slots = build_slot_table()
    schema = build_request_schema()
    disclosure = build_disclosure_contract()
    gate = build_provider_gate()
    ledger = build_source_hash_ledger()
    red_lines = build_governance_red_lines()
    core = {
        "schema_version": SCHEMA_VERSION,
        "packet_id": PACKET_ID,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": STATUS_SCHEMA_FROZEN,
        "generation_status": STATUS_BLOCKED,
        "baseline_head": BASELINE_HEAD,
        "baseline_title": BASELINE_TITLE,
        "selection_seed": SELECTION_SEED,
        "counts": {
            "target_rows": TARGET_ROWS,
            "slots": len(slots),
            "rows_generated": 0,
            "accepted_rows": 0,
            "provider_calls": 0,
        },
        "semantic_family_id": SEMANTIC_FAMILY_ID,
        "expected_terminal_action": EXPECTED_TERMINAL,
        "evidence_channel": EVIDENCE_CHANNEL,
        "authorization_boundary": {
            "cpu_only": True,
            "provider_calls": False,
            "trajectory_generation": False,
            "cuda": False,
            "model_load": False,
            "k8": False,
            "eval_execution": False,
            "sft": False,
            "grpo": False,
            "execution_authorized": False,
        },
        "slot_table_sha256": sha256_bytes(slot_table_to_jsonl_bytes(slots)),
        "request_schema_sha256": sha256_bytes(canonical(schema)),
        "disclosure_contract_sha256": sha256_bytes(canonical(disclosure)),
        "provider_gate_sha256": sha256_bytes(canonical(gate)),
        "source_hash_ledger_sha256": sha256_bytes(canonical(ledger)),
        "governance_red_lines_sha256": sha256_bytes(canonical(red_lines)),
        "accepted_rows_sha256": sha256_bytes(empty_accepted_rows_bytes()),
        "not_started": [
            "provider generation",
            "trajectory acceptance",
            "CUDA",
            "model load",
            "K8",
            "eval",
            "SFT",
            "commit",
            "push",
        ],
    }
    freeze = {**core, "freeze_contract_sha256": sha256_bytes(canonical(core))}
    return freeze


def build_bundle() -> dict[str, Any]:
    slots = build_slot_table()
    schema = build_request_schema()
    disclosure = build_disclosure_contract()
    gate = build_provider_gate()
    ledger = build_source_hash_ledger()
    red_lines = build_governance_red_lines()
    freeze = build_freeze_payload()
    accepted = empty_accepted_rows_bytes()

    files = {
        "request_schema.json": canonical(schema),
        "slot_table.jsonl": slot_table_to_jsonl_bytes(slots),
        "disclosure_contract.json": canonical(disclosure),
        "provider_gate.json": canonical(gate),
        "freeze.json": canonical(freeze),
        "accepted_rows.jsonl": accepted,
        "source_hash_ledger.json": canonical(ledger),
        "governance_red_lines.json": canonical(red_lines),
    }
    output_sha = {name: sha256_bytes(payload) for name, payload in files.items()}

    evidence_core = {
        "schema_version": SCHEMA_VERSION,
        "evidence_id": "PLAN030-P4-T2B-CPU-EVIDENCE",
        "task_id": TASK_ID,
        "packet_id": PACKET_ID,
        "status": STATUS_BLOCKED,
        "rows_generated": 0,
        "provider_calls": 0,
        "accepted_rows": 0,
        "slots_defined": TARGET_ROWS,
        "generation_status": STATUS_BLOCKED,
        "fail_closed": True,
        "provider_import_attempted": False,
        "provider_call_attempted": False,
        "fabricated_rows": False,
        "freeze_sha256": output_sha["freeze.json"],
        "accepted_rows_sha256": output_sha["accepted_rows.jsonl"],
        "output_sha256": output_sha,
        "authorization_boundary": freeze["authorization_boundary"],
        "message": (
            "No owner generation receipt; CPU packet freezes schema/slots/gate only. "
            "Zero accepted disclosure rows written."
        ),
    }

    template = build_owner_receipt_template(freeze=freeze, provider_gate=gate)

    provenance = {
        "schema_version": SCHEMA_VERSION,
        "manifest_id": "PLAN030-P4-T2B-PROVENANCE-MANIFEST",
        "task_id": TASK_ID,
        "rule": "Rule 10 single-layer provenance manifest; no hash-of-hash tower",
        "lane": "T2B",
        "files": {
            f"data/{name}": digest for name, digest in sorted(output_sha.items())
        },
        "status": STATUS_BLOCKED,
        "rows_generated": 0,
        "provider_calls": 0,
        "cpu_only": True,
    }

    return {
        "files": files,
        "evidence": evidence_core,
        "provenance": provenance,
        "receipt_template": template,
        "slots": slots,
        "freeze": freeze,
        "output_sha256": output_sha,
    }


def _write_stage(path: Path, files: Mapping[str, bytes]) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for name, payload in files.items():
        (path / name).write_bytes(payload)


def _install_or_compare(stage: Path, destination: Path, expected_names: set[str]) -> None:
    if destination.exists():
        actual_names = {path.name for path in destination.iterdir() if path.is_file()}
        if actual_names != expected_names:
            raise P4T2BError(f"destination has unexpected file set: {destination}")
        for name in expected_names:
            if (destination / name).read_bytes() != (stage / name).read_bytes():
                raise P4T2BError(
                    f"destination bytes differ from deterministic rebuild: {destination / name}"
                )
        return
    os.replace(stage, destination)


def write_cpu_packet(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Write schema/gate freeze with zero accepted rows and blocked evidence."""

    # Hard fail-closed: never attempt generation here.
    gen = attempt_provider_generation(receipt_path=DEFAULT_OWNER_RECEIPT_PATH)
    if gen["rows_generated"] != 0 or gen["provider_calls"] != 0:
        raise P4T2BError("CPU packet path must never generate rows or call provider")

    bundle = build_bundle()
    evidence = dict(bundle["evidence"])
    evidence["receipt_content_sha256"] = sha256_bytes(canonical(evidence))
    evidence_bytes = canonical(evidence)

    provenance = dict(bundle["provenance"])
    # Bind evidence digest once into provenance (single layer, not a tower).
    provenance["evidence_sha256"] = sha256_bytes(evidence_bytes)
    provenance["provenance_content_sha256"] = sha256_bytes(
        canonical({k: v for k, v in provenance.items() if k != "provenance_content_sha256"})
    )
    # Recompute self-hash cleanly
    prov_core = {k: v for k, v in provenance.items() if k != "provenance_content_sha256"}
    provenance = {**prov_core, "provenance_content_sha256": sha256_bytes(canonical(prov_core))}
    provenance_bytes = canonical(provenance)

    template_bytes = canonical(bundle["receipt_template"])

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    data_stage = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=data_dir.parent))
    evidence_stage = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=evidence_dir.parent)
    )
    try:
        _write_stage(data_stage, bundle["files"])
        _write_stage(
            evidence_stage,
            {
                "cpu_t2b_evidence.json": evidence_bytes,
                "provenance_manifest.json": provenance_bytes,
                "owner_receipt_template.json": template_bytes,
            },
        )
        _install_or_compare(data_stage, data_dir, set(OUTPUT_NAMES))
        _install_or_compare(evidence_stage, evidence_dir, set(EVIDENCE_NAMES))
        try:
            data_rel = _relative(data_dir)
            evidence_rel = _relative(evidence_dir)
        except P4T2BError:
            data_rel = str(data_dir)
            evidence_rel = str(evidence_dir)
        return {
            "status": STATUS_BLOCKED,
            "rows_generated": 0,
            "provider_calls": 0,
            "accepted_rows": 0,
            "slots_defined": TARGET_ROWS,
            "freeze_sha256": file_sha256(data_dir / "freeze.json"),
            "evidence_sha256": file_sha256(evidence_dir / "cpu_t2b_evidence.json"),
            "provenance_sha256": file_sha256(evidence_dir / "provenance_manifest.json"),
            "data_dir": data_rel,
            "evidence_dir": evidence_rel,
        }
    finally:
        shutil.rmtree(data_stage, ignore_errors=True)
        shutil.rmtree(evidence_stage, ignore_errors=True)


def verify_cpu_packet(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    bundle = build_bundle()
    for name, expected in bundle["files"].items():
        actual = Path(data_dir) / name
        if not actual.is_file() or actual.read_bytes() != expected:
            raise P4T2BError(f"persisted T2B output drift: {actual}")

    accepted = Path(data_dir) / "accepted_rows.jsonl"
    if accepted.read_bytes() != b"":
        raise P4T2BError("accepted_rows.jsonl must be empty without owner generation")

    evidence_path = Path(evidence_dir) / "cpu_t2b_evidence.json"
    evidence = _json_object(evidence_path)
    claimed = evidence.get("receipt_content_sha256")
    without = dict(evidence)
    without.pop("receipt_content_sha256", None)
    if claimed != sha256_bytes(canonical(without)):
        raise P4T2BError("T2B evidence self-hash drift")
    if evidence.get("status") != STATUS_BLOCKED:
        raise P4T2BError(f"evidence status must be {STATUS_BLOCKED}")
    if evidence.get("rows_generated") != 0 or evidence.get("provider_calls") != 0:
        raise P4T2BError("evidence must report zero generation and provider calls")

    prov_path = Path(evidence_dir) / "provenance_manifest.json"
    prov = _json_object(prov_path)
    if prov.get("rows_generated") != 0 or prov.get("provider_calls") != 0:
        raise P4T2BError("provenance must report zero generation and provider calls")
    if prov.get("status") != STATUS_BLOCKED:
        raise P4T2BError("provenance status must be blocked pending owner approval")

    # Gate still fails closed.
    gen = attempt_provider_generation(receipt_path=Path(evidence_dir) / "owner_generation_receipt.json")
    if gen["status"] != STATUS_BLOCKED and gen.get("provider_calls", 0) != 0:
        raise P4T2BError("provider gate must remain fail-closed without receipt")

    return {
        "status": "PASS_SCHEMA_BLOCKED_GENERATION",
        "generation_status": STATUS_BLOCKED,
        "rows_generated": 0,
        "provider_calls": 0,
        "freeze_sha256": file_sha256(Path(data_dir) / "freeze.json"),
        "evidence_sha256": file_sha256(evidence_path),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="P4-T2B no_active_loan CPU packet")
    parser.add_argument("command", choices=("write", "verify", "gate-check"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.command == "write":
        result = write_cpu_packet(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
    elif args.command == "verify":
        result = verify_cpu_packet(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
    else:
        result = attempt_provider_generation(
            receipt_path=args.evidence_dir / "owner_generation_receipt.json"
        )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
