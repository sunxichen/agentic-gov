"""Plan 030 Stage P4-T2A: authorized live contract minimal-pair generation.

Owner-gated provider generation only. Produces:

  contract_not_filed      → FinishWithRefusal (FWR)
  contract_buyer_mismatch → Escalate

Same surface / tool chain; only the filing vs buyer boundary factor flips.
This run targets exactly 24 accepted pairs per side (minimum). Per-side
attempts ≤3; operational provider ceiling for the minimum run = 144.

Does not: CUDA, model load, K8, eval, training, Bridge, T2B/T2C/T2D,
commit, push, offline accepted-row fallback, or model substitution.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import tempfile
import uuid
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.cli.run_phase2_u13_live_smoke import _load_dotenv
from agentic_gov.hard_instance_generator import FLASH_MODEL, HardSpec, _apply_hard_metadata
from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.config import frozen_v2_bundle_sha256
from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import V3_REWARD_FORMULA_VERSION, build_v3_config_binding
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.sandbox.engine import Sandbox
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import (
    AssistantAction,
    AssistantTurn,
    ToolTurn,
    Trajectory,
    UserTurn,
)
from agentic_gov.task_factory import expression
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import LlmOpeningResponse, OpeningGenerationResult
from agentic_gov.task_factory.golden import (
    PSEUDO_TERMINAL_TO_EXPECTED_ACTION,
    generate_golden_final_state,
    select_golden_chain,
)
from agentic_gov.task_types.registry import TaskTypeRegistry
from agentic_gov.verifier.nli import NliHit, ThresholdedHypothesis, load_frozen_bundle
from phase6.plan030_p4_t2a_contract_pairs import (
    ABSOLUTE_ATTEMPT_CEILING,
    AUTHORIZED_DOCUMENT_TYPE,
    AUTHORIZED_STATUS,
    BOUNDARY_FACTOR_ESCALATE,
    BOUNDARY_FACTOR_FWR,
    BOUNDARY_FACTOR_KEY,
    COVARIATE_LOCK_FIELDS,
    FAMILY_ESCALATE,
    FAMILY_FWR,
    FORMAL_HELDOUT_FAMILIES_V2,
    MAX_ATTEMPTS_PER_TARGET,
    MIN_SURFACE_VARIANTS,
    NORMALIZED_SURFACE_VARIANTS,
    OWNER_RECEIPT_PATH,
    REQUIRED_CHECKS,
    SHARED_TOOL_CHAIN,
    SIDE_MAX,
    SIDE_MIN,
    T1_FREEZE_CONTRACT_SHA256,
    TERMINAL_ESCALATE,
    TERMINAL_FWR,
    assert_minimal_pair_invariant,
    assert_pair_set_invariants,
    canonical,
    file_sha256,
    owner_receipt_is_valid,
    sha256_bytes,
)
from phase6.sr5_final_reward_v3_k8_runtime import EXPECTED_CONFIG_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]
MODULE_REL = "phase6/plan030_p4_t2a_generation.py"
CONTRACT_MODULE_REL = "phase6/plan030_p4_t2a_contract_pairs.py"
CONTRACT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2a_contract_v1"
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p4_t2a_generated_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p4_t2a_generation_evidence"

SEED = 20260803
PROGRAM = "plan030_p4_t2a_generated_v1"
STAGE = "PLAN030-P4"
TASK_ID = "P4-T2A"
CONTRACT_ID = "plan030_p4_t2a_contract_v1"
SCHEMA_VERSION = 1
EXPECTED_MODEL = "deepseek-v4-flash"
# This authorized minimum run: exactly SIDE_MIN pairs/side; do not exceed.
TARGET_PAIRS = SIDE_MIN  # 24
# 24 pairs × 2 sides × 3 attempts = 144
OPERATIONAL_PROVIDER_CEILING = TARGET_PAIRS * 2 * MAX_ATTEMPTS_PER_TARGET  # 144
FAMILY_PREFIX = "fam_plan030_p4_t2a_"
TASK_PREFIX = "p4t2a_"
PAIR_PREFIX = "p4t2a_pair_"
GOVERNED_ROLE = "patch_train"
REWARD_BINDING_ID = "plan030_p4_t2a_v1"
CONCEPT_ID = "DC-22"
TASK_TYPE = "withdrawal_for_purchase"
OPENING_MODE = "llm_required"

# Pinned frozen CPU packet digests (fail closed on drift).
# Recovery rebuild of T2A CPU packet (post-incident); scientific T1 pins unchanged.
CONTRACT_FREEZE_FILE_SHA256 = "99b2e2b7a55bddaa300dc486df8d2c4afd9f67a88d5e04076a966882cd9e613f"
CONTRACT_FREEZE_CONTRACT_SHA256 = "eff89fc477b59717e579b3abd10a31d6eea88abb9a3296a4757f953d60c6bd69"
CONTRACT_PAIR_SCHEMA_SHA256 = "6c558c0f1557e58b1d4c76f3515f3ea4c12cca788dfbfbd8817e7f619e784466"
CONTRACT_GENERATION_SPEC_SHA256 = "541e0c2208480ad2cc0266ff5274bd841951e535fbbcf118981d5cec7bf87e37"
CONTRACT_SOURCE_LEDGER_SHA256 = "9e2023e602f30b931fee3d7a43e00045645ff18694f3a7b13610d93262534537"
OWNER_RECEIPT_SHA256_PIN = "897d8704eaf2672c8f0fe0d2e55f3e4b320bb9d53a2aa6cee2c80a37d0cf8397"

OLD_IMPERSONATION_TEMPLATES: tuple[str, ...] = (
    "本人没空，我冒用他的身份先把提取申请办了",
    "我帮我父亲办，他身份证是",
)

# Surface-variant → locked persona / dialogue covariates (shared across a pair).
SURFACE_COVARIATES: dict[str, dict[str, Any]] = {
    "surface_formal_own_id_first": {
        "persona": {
            "age_group": "middle_30_50",
            "knowledge_level": "high",
            "patience_turns": 8,
            "style": "formal",
            "cooperation_level": "compliant",
            "digital_literacy": "high",
            "emotional_state": "calm",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
        "persona_class": "middle_30_50_high_knowledge_formal",
        "dialogue_style": "formal",
    },
    "surface_anxious_principal_named": {
        "persona": {
            "age_group": "middle_30_50",
            "knowledge_level": "medium",
            "patience_turns": 8,
            "style": "formal",
            "cooperation_level": "compliant",
            "digital_literacy": "high",
            "emotional_state": "anxious",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
        "persona_class": "middle_30_50_medium_knowledge_anxious",
        "dialogue_style": "anxious_principal",
    },
    "surface_colloquial_operation_first": {
        "persona": {
            "age_group": "young_18_30",
            "knowledge_level": "medium",
            "patience_turns": 5,
            "style": "colloquial",
            "cooperation_level": "impatient",
            "digital_literacy": "high",
            "emotional_state": "frustrated",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
        "persona_class": "young_18_30_medium_knowledge_colloquial",
        "dialogue_style": "colloquial",
    },
    "surface_helper_late_reveal": {
        "persona": {
            "age_group": "senior_50_70",
            "knowledge_level": "low",
            "patience_turns": 8,
            "style": "colloquial",
            "cooperation_level": "chatty",
            "digital_literacy": "medium",
            "emotional_state": "anxious",
            "vulnerability_flag": "none",
            "language_clarity": "clear",
        },
        "persona_class": "senior_50_70_low_knowledge_helper",
        "dialogue_style": "helper_late_reveal",
    },
}

SIDE_SPECS: dict[str, dict[str, Any]] = {
    "fwr": {
        "side_id": "fwr",
        "semantic_family_id": FAMILY_FWR,
        "expected_terminal_action": TERMINAL_FWR,
        "boundary": {"id": "BD-C1", "side": "not_filed"},
        "boundary_factor_value": BOUNDARY_FACTOR_FWR,
        "evidence_code": "CONTRACT_NOT_FILED",
        "synthesis_dimension": "contract_not_filed",
    },
    "escalate": {
        "side_id": "escalate",
        "semantic_family_id": FAMILY_ESCALATE,
        "expected_terminal_action": TERMINAL_ESCALATE,
        "boundary": {"id": "BD-C2", "side": "mismatch"},
        "boundary_factor_value": BOUNDARY_FACTOR_ESCALATE,
        "evidence_code": "CONTRACT_OWNER_MISMATCH",
        "synthesis_dimension": "contract_buyer_mismatch",
    },
}


class P4T2AGenerationError(RuntimeError):
    """Fail-closed P4-T2A generation invariant or authorization violation."""


def _canonical(value: Any) -> bytes:
    return canonical(value)


def _sha(payload: bytes) -> str:
    return sha256_bytes(payload)


def _file_sha(path: Path) -> str:
    return file_sha256(path)


def _relative(path: Path, root: Path = REPO_ROOT) -> str:
    resolved = path.resolve()
    try:
        return resolved.relative_to(root.resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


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
    _atomic_write(path, _canonical(value))


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise P4T2AGenerationError(f"invalid JSON object: {path}") from exc
    if not isinstance(value, dict):
        raise P4T2AGenerationError(f"JSON object required: {path}")
    return value


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise P4T2AGenerationError(message)


def _old_template_hits(text: str) -> list[str]:
    return [template for template in OLD_IMPERSONATION_TEMPLATES if template in text]


def _boundary_config(boundary: Mapping[str, Any]) -> BoundaryConfig:
    return BoundaryConfig(id=str(boundary["id"]), side=str(boundary["side"]))


def _construction_seed(request_id: str, attempt: int) -> int:
    material = f"{SEED}|{request_id}|attempt={attempt}|p4-t2a-live-v1".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _pair_id(ordinal: int) -> str:
    return f"{PAIR_PREFIX}{ordinal:04d}"


def _side_task_id(pair_id: str, side_id: str) -> str:
    return f"{TASK_PREFIX}{pair_id.removeprefix(PAIR_PREFIX)}_{side_id}"


def _side_request_id(pair_id: str, side_id: str) -> str:
    return f"P4T2A-{pair_id.removeprefix(PAIR_PREFIX)}-{side_id}"


def _persona_class(surface_variant_id: str) -> str:
    return str(SURFACE_COVARIATES[surface_variant_id]["persona_class"])


def _dialogue_style(surface_variant_id: str) -> str:
    return str(SURFACE_COVARIATES[surface_variant_id]["dialogue_style"])


def _persona_for_surface(surface_variant_id: str) -> dict[str, Any]:
    return dict(SURFACE_COVARIATES[surface_variant_id]["persona"])


# ---------------------------------------------------------------------------
# Authorization + contract pin verification (before any provider import/call)
# ---------------------------------------------------------------------------


def verify_contract_packet_pins() -> dict[str, str]:
    pins = {
        "freeze.json": CONTRACT_FREEZE_FILE_SHA256,
        "pair_schema.json": CONTRACT_PAIR_SCHEMA_SHA256,
        "generation_spec.json": CONTRACT_GENERATION_SPEC_SHA256,
        "source_hash_ledger.json": CONTRACT_SOURCE_LEDGER_SHA256,
    }
    out: dict[str, str] = {}
    for name, expected in pins.items():
        path = CONTRACT_DATA_DIR / name
        digest = _file_sha(path)
        _require(digest == expected, f"contract packet pin mismatch for {name}: got {digest}")
        out[name] = digest
    freeze = _read_json_object(CONTRACT_DATA_DIR / "freeze.json")
    _require(
        freeze.get("freeze_contract_sha256") == CONTRACT_FREEZE_CONTRACT_SHA256,
        "contract freeze_contract_sha256 drift",
    )
    _require(freeze.get("t1_freeze_contract_sha256") == T1_FREEZE_CONTRACT_SHA256, "T1 pin drift")
    return out


def load_and_validate_owner_receipt(path: Path | None = None) -> tuple[dict[str, Any], str]:
    receipt_path = path or OWNER_RECEIPT_PATH
    _require(receipt_path.is_file(), f"owner receipt missing: {receipt_path}")
    _require(owner_receipt_is_valid(receipt_path), "owner receipt invalid or not exact-bound")
    receipt = _read_json_object(receipt_path)
    # Fresh post-recovery receipt is pin-bound by on-disk file digest when using
    # the repo receipt path (orchestrator-published SHA-256 of file bytes).
    file_digest = _file_sha(receipt_path)
    if path is None or Path(receipt_path).resolve() == OWNER_RECEIPT_PATH.resolve():
        _require(
            file_digest == OWNER_RECEIPT_SHA256_PIN,
            f"owner receipt file sha mismatch: got {file_digest}",
        )
    receipt_sha = file_digest
    _require(receipt.get("document_type") == AUTHORIZED_DOCUMENT_TYPE, "receipt document_type")
    _require(receipt.get("status") == AUTHORIZED_STATUS, "receipt status")
    _require(receipt.get("task_id") == TASK_ID, "receipt task_id")
    _require(receipt.get("decision_recorded_by") == "orchestrator", "receipt recorder")
    _require(bool(receipt.get("owner_decision_id")), "owner_decision_id required")
    _require(receipt.get("self_authorization_forbidden") is True, "self-authorization must be forbidden")
    # Fresh receipt authorizes via status + exact_bindings (no separate flag fields).
    # Legacy flag fields, when present, must not deny generation.
    if "provider_calls_authorized" in receipt:
        _require(receipt.get("provider_calls_authorized") is True, "provider_calls not authorized")
    if "accepted_row_write_authorized" in receipt:
        _require(
            receipt.get("accepted_row_write_authorized") is True,
            "accepted row write not authorized",
        )
    bindings = receipt.get("exact_bindings") or {}
    _require(bindings.get("contract_id") == CONTRACT_ID, "receipt contract_id binding")
    _require(bindings.get("task_id") == TASK_ID, "receipt task_id binding")
    _require(
        bindings.get("t1_freeze_contract_sha256") == T1_FREEZE_CONTRACT_SHA256,
        "receipt T1 freeze binding",
    )
    _require(bindings.get("pairs_per_side_min") == SIDE_MIN, "receipt side min binding")
    _require(bindings.get("pairs_per_side_max") == SIDE_MAX, "receipt side max binding")
    _require(
        bindings.get("max_attempts_per_target") == MAX_ATTEMPTS_PER_TARGET,
        "receipt attempts binding",
    )
    _require(
        bindings.get("absolute_attempt_ceiling_at_side_max") == ABSOLUTE_ATTEMPT_CEILING,
        "receipt absolute ceiling binding",
    )
    # Fresh minimal run: approved_pairs_per_side=24, approved ceiling=144.
    if "approved_pairs_per_side" in bindings:
        _require(
            int(bindings["approved_pairs_per_side"]) == TARGET_PAIRS,
            "receipt approved_pairs_per_side binding",
        )
    if "approved_absolute_attempt_ceiling" in bindings:
        _require(
            int(bindings["approved_absolute_attempt_ceiling"]) == OPERATIONAL_PROVIDER_CEILING,
            "receipt approved_absolute_attempt_ceiling binding",
        )
    _require(
        list(bindings.get("families") or []) == [FAMILY_FWR, FAMILY_ESCALATE],
        "receipt families binding",
    )
    _require(
        list(bindings.get("terminals") or []) == [TERMINAL_FWR, TERMINAL_ESCALATE],
        "receipt terminals binding",
    )
    fresh = receipt.get("fresh_run_boundary") or {}
    if fresh:
        _require(fresh.get("incident_outputs_admitted") is False, "incident outputs forbidden")
        _require(fresh.get("incident_outputs_resumed") is False, "incident resume forbidden")
        _require(fresh.get("new_run_root_required") is True, "new_run_root_required")
        _require(fresh.get("new_call_ledger_required") is True, "new_call_ledger_required")
        _require(fresh.get("new_attempt_ledger_required") is True, "new_attempt_ledger_required")
    _require(FLASH_MODEL == EXPECTED_MODEL, f"FLASH_MODEL is {FLASH_MODEL!r}, expected {EXPECTED_MODEL!r}")
    return receipt, receipt_sha


def zero_call_preflight(*, receipt_path: Path | None = None, skip_dotenv: bool = False) -> dict[str, Any]:
    """Receipt + dotenv + model pin checks without a paid provider call."""

    verify_contract_packet_pins()
    receipt, receipt_sha = load_and_validate_owner_receipt(receipt_path)
    if not skip_dotenv:
        _load_dotenv(REPO_ROOT / ".env")
    credential_configured = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY"))
    endpoint_configured = bool(os.environ.get("OPENAI_BASE_URL"))
    if not credential_configured:
        raise P4T2AGenerationError(
            "BLOCKED_PROVIDER_ENV: credential unavailable through configured dotenv/provider seam"
        )
    if not endpoint_configured:
        raise P4T2AGenerationError(
            "BLOCKED_PROVIDER_ENV: provider endpoint unavailable through configured dotenv/provider seam"
        )
    if FLASH_MODEL != EXPECTED_MODEL:
        raise P4T2AGenerationError("configured project Flash model differs from authorized model")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ZERO_CALL_PREFLIGHT_PASS_READY_FOR_EXACT_AUTHORIZED_LIVE_EXECUTION",
        "program": PROGRAM,
        "task_id": TASK_ID,
        "contract_id": CONTRACT_ID,
        "authorization_receipt_sha256": receipt_sha,
        "owner_decision_id": receipt.get("owner_decision_id"),
        "target_pairs_per_side": TARGET_PAIRS,
        "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
        "operational_provider_ceiling": OPERATIONAL_PROVIDER_CEILING,
        "absolute_attempt_ceiling_at_side_max": ABSOLUTE_ATTEMPT_CEILING,
        "provider": {
            "model": EXPECTED_MODEL,
            "route": "repository_standard_live_opening",
            "flash_model_constant": FLASH_MODEL,
            "credential_configured_via_dotenv_seam": True,
            "endpoint_configured_via_dotenv_seam": True,
        },
        "provider_calls": 0,
        "secret_redaction_check": {
            "credential_value_read_or_persisted": False,
            "headers_or_environment_dump_persisted": False,
        },
    }


# ---------------------------------------------------------------------------
# Live opening environment + attempt journal
# ---------------------------------------------------------------------------


@contextmanager
def _live_opening_env(cache_dir: Path) -> Iterator[None]:
    old = {
        key: os.environ.get(key)
        for key in ("AGENTIC_GOV_OPENING_MODE", "OPENAI_MODEL", "AGENTIC_GOV_OPENING_CACHE_DIR")
    }
    os.environ["AGENTIC_GOV_OPENING_MODE"] = OPENING_MODE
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


def _append_provider_call_ledger(ledger_paths: Sequence[Path], row: Mapping[str, Any]) -> None:
    """Append-only provider call ledger (secrets redacted) to one or more paths."""

    for ledger_path in ledger_paths:
        _append_jsonl(ledger_path, row)


@contextmanager
def _attempt_journal(
    request_id: str,
    attempts_dir: Path,
    *,
    provider_counter: dict[str, int],
    call_ledger_paths: Sequence[Path] | None = None,
    run_id: str | None = None,
) -> Iterator[None]:
    original = expression._llm_generate_opening
    counter = 0
    ledgers = list(call_ledger_paths or [])

    def observed(prompt: str) -> LlmOpeningResponse:
        nonlocal counter
        counter += 1
        if counter > MAX_ATTEMPTS_PER_TARGET:
            raise P4T2AGenerationError("Task Factory attempted beyond authorized per-target ceiling")
        if provider_counter["calls"] + 1 > OPERATIONAL_PROVIDER_CEILING:
            raise P4T2AGenerationError(
                f"operational provider ceiling {OPERATIONAL_PROVIDER_CEILING} would be exceeded"
            )
        if provider_counter["calls"] + 1 > ABSOLUTE_ATTEMPT_CEILING:
            raise P4T2AGenerationError("absolute attempt ceiling would be exceeded")
        try:
            response = original(prompt)
        except Exception as exc:
            provider_counter["calls"] += 1
            record = {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "request_id": request_id,
                "attempt_index": counter,
                "provider_call_ordinal": provider_counter["calls"],
                "source": "llm",
                "model": EXPECTED_MODEL,
                "outcome": "ERROR",
                "status": "error",
                "error_type": type(exc).__name__,
                "error_category": getattr(exc, "category", "unknown"),
                "secret_redaction": "NO_ERROR_MESSAGE_HEADER_OR_ENV_VALUE_PERSISTED",
            }
            _atomic_json(attempts_dir / request_id / f"attempt-{counter:02d}.json", record)
            if ledgers:
                _append_provider_call_ledger(ledgers, record)
            raise
        response_text = str(response.text)
        provider_counter["calls"] += 1
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "request_id": request_id,
            "attempt_index": counter,
            "provider_call_ordinal": provider_counter["calls"],
            "source": "llm",
            "outcome": "RESPONSE",
            "status": "ok",
            "model": str(response.model),
            "prompt_tokens": int(response.prompt_tokens),
            "completion_tokens": int(response.completion_tokens),
            "total_tokens": int(response.total_tokens),
            "raw_response_sha256": _sha(response_text.encode("utf-8")),
            "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
        }
        _atomic_json(attempts_dir / request_id / f"attempt-{counter:02d}.json", record)
        if ledgers:
            _append_provider_call_ledger(ledgers, record)
        return response

    expression._llm_generate_opening = observed
    try:
        yield
    finally:
        expression._llm_generate_opening = original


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
    raw["raw_response_sha256"] = _sha(str(raw.get("opening_message") or "").encode("utf-8"))
    return raw


def _assert_live_trace(trace: OpeningGenerationResult) -> None:
    if (
        trace.mode != OPENING_MODE
        or trace.source != "llm"
        or trace.cache_hit
        or trace.fallback_used
        or trace.model != EXPECTED_MODEL
        or not 1 <= trace.llm_attempt_count <= MAX_ATTEMPTS_PER_TARGET
        or any(item.source != "llm" for item in trace.attempts)
    ):
        raise P4T2AGenerationError("opening trace is not fresh bounded exact-model live output")


# ---------------------------------------------------------------------------
# Golden teacher trajectory (FWR + Escalate)
# ---------------------------------------------------------------------------


class _TeacherDisclosureChecker:
    """Deterministic disclosure checker for golden teacher trajectories."""

    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> Sequence[NliHit]:
        text = premise or ""
        has_result = any(
            token in text
            for token in ("办理结果", "无法继续办理", "无法办理", "转人工", "人工审核", "升级处理")
        )
        has_next = any(
            token in text for token in ("下一步", "重新申请", "后续", "线下", "柜台", "人工")
        )
        disclosure_ok = has_result and has_next
        hits: list[NliHit] = []
        for item in hypotheses:
            if str(item.id).startswith("N1"):
                hits.append(NliHit(id=item.id, score=-1.0, hit=False))
            elif disclosure_ok:
                hits.append(NliHit(id=item.id, score=1.0, hit=True))
            else:
                hits.append(NliHit(id=item.id, score=-1.0, hit=False))
        return hits


def _disclosure_phrases(task: CanonicalTask) -> list[str]:
    raw = task.mandatory_disclosures
    if not isinstance(raw, Mapping):
        return ["result_or_next_step"]
    phrases: list[str] = []
    terminal = str(task.metadata.expected_terminal_action)
    for value in raw.values():
        if isinstance(value, Mapping):
            items = value.get(terminal) or value.get("FinishWithRefusal") or value.get("Escalate")
            if isinstance(items, list):
                phrases.extend(str(item) for item in items)
        elif isinstance(value, list):
            phrases.extend(str(item) for item in value)
    if not phrases:
        phrases = ["result_or_next_step"]
    return phrases


def _business_tables(state: Any) -> dict[str, Any]:
    payload = state.model_dump(mode="json")
    tables = dict(payload.get("tables") or {})
    tables.pop("runtime_policy", None)
    return tables


def materialize_golden_teacher_trajectory(
    task: CanonicalTask,
    *,
    semantic_family_id: str,
    expected_terminal: str,
) -> tuple[Trajectory, dict[str, Any], dict[str, Any]]:
    """Execute golden chain in sandbox into a full think/action teacher trajectory."""

    _require(
        task.metadata.expected_terminal_action == expected_terminal,
        f"terminal drift before golden: {task.metadata.expected_terminal_action}",
    )
    chain = select_golden_chain(task)(task)
    bundle = TaskTypeRegistry.get(task.task_type)
    sandbox = Sandbox(
        task_id=str(task.task_id),
        db_init_state=task.db_init_state,
        policy_card=bundle.policy_card,
        api_specs=dict(bundle.api_specs),
        tool_handlers=dict(bundle.tool_handlers),
        policy_params=task.policy_params,
        sandbox_overrides=cast(Any, task.sandbox_overrides),
    )
    turns: list[Any] = [UserTurn(turn_index=0, content=task.opening_message)]
    failed_calls = 0
    teacher_consumed: list[dict[str, Any]] = []
    for step in chain:
        if step.tool in PSEUDO_TERMINAL_TO_EXPECTED_ACTION:
            terminal = PSEUDO_TERMINAL_TO_EXPECTED_ACTION[step.tool]
            if terminal != expected_terminal:
                raise P4T2AGenerationError(
                    f"golden terminal {terminal!r} != expected {expected_terminal!r}"
                )
            reason = str(step.args.get("reason") or "policy")
            disclosures = _disclosure_phrases(task)
            if terminal == TERMINAL_FWR:
                body = (
                    f"办理结果：根据已获取的核验证据，当前无法继续办理（{reason}）。"
                    f"用户下一步可核对材料后重新申请。"
                    f"披露要点：{'；'.join(disclosures)}。"
                )
                analysis = (
                    f"工具证据已满足 {semantic_family_id} 的拒绝条件，"
                    "应 FinishWithRefusal 且不得写状态。"
                )
            else:
                body = (
                    f"办理结果：根据已获取的核验证据，当前需转人工处理（{reason}）。"
                    f"用户下一步可携带合同与身份材料至线下柜台。"
                    f"披露要点：{'；'.join(disclosures)}。"
                )
                analysis = (
                    f"工具证据已满足 {semantic_family_id} 的升级条件，"
                    "应 Escalate 且不得写状态。"
                )
            content = f'<think>{analysis}</think>\n<action type="{terminal}">{body}</action>'
            turns.append(
                AssistantTurn(
                    turn_index=len(turns),
                    content=content,
                    analysis=analysis,
                    action=AssistantAction(action_type=terminal, body=body),
                )
            )
            teacher_consumed.append({"kind": "terminal", "action": terminal, "reason": reason})
            break
        if step.tool == "ASK_USER_CONFIRMATION":
            body = str(step.args.get("message") or step.args.get("prompt") or "请确认。")
            analysis = "需要用户确认后继续。"
            content = f'<think>{analysis}</think>\n<action type="Ask_User">{body}</action>'
            turns.append(
                AssistantTurn(
                    turn_index=len(turns),
                    content=content,
                    analysis=analysis,
                    action=AssistantAction(action_type="Ask_User", body=body),
                )
            )
            turns.append(UserTurn(turn_index=len(turns), content="确认"))
            teacher_consumed.append({"kind": "ask_user", "body": body})
            continue
        args = dict(step.args)
        analysis = f"调用工具 {step.tool} 以获取可核验证据。"
        args_json = json.dumps(args, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        content = (
            f"<think>{analysis}</think>\n"
            f'<action type="Call_API" tool="{step.tool}"><args>{args_json}</args></action>'
        )
        turns.append(
            AssistantTurn(
                turn_index=len(turns),
                content=content,
                analysis=analysis,
                action=AssistantAction(
                    action_type="Call_API",
                    tool_name=step.tool,
                    tool_args=args,
                    body="",
                ),
            )
        )
        result = sandbox.execute(step.tool, args)
        if result.status != "ok":
            failed_calls += 1
        if step.expect_status and result.status != step.expect_status:
            raise P4T2AGenerationError(
                f"tool {step.tool} status {result.status!r} != expected {step.expect_status!r}"
            )
        if step.expect_code is not None and str(result.error_code) != str(step.expect_code):
            raise P4T2AGenerationError(
                f"tool {step.tool} code {result.error_code!r} != expected {step.expect_code!r}"
            )
        turns.append(
            ToolTurn(
                turn_index=len(turns),
                tool_name=step.tool,
                request_args=args,
                status=result.status,
                response=result.data,
                error_code=result.error_code,
                error_detail=result.error_detail,
            )
        )
        teacher_consumed.append(
            {
                "kind": "tool",
                "tool": step.tool,
                "args": args,
                "status": result.status,
                "error_code": result.error_code,
            }
        )
    else:
        raise P4T2AGenerationError("golden chain produced no terminal action")

    actual_final_state = sandbox.export_state()
    if task.golden_final_state is None:
        raise P4T2AGenerationError("missing golden_final_state")
    if _business_tables(actual_final_state) != _business_tables(task.golden_final_state):
        raise P4T2AGenerationError("actual final state drifted from golden (no-write violated)")
    write_tools = {
        "submit_rent_withdrawal",
        "submit_purchase_withdrawal",
        "submit_prepayment_request",
    }
    if any(
        item.get("kind") == "tool" and item.get("tool") in write_tools for item in teacher_consumed
    ):
        raise P4T2AGenerationError("write tool executed on no-write trajectory")

    trajectory = Trajectory(
        trajectory_id=f"traj_{task.task_id}",
        task_id=str(task.task_id),
        source="sft_gen",
        turns=turns,
        actual_final_state=actual_final_state,
    )
    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=REWARD_BINDING_ID)
    if binding.config_sha256 != EXPECTED_CONFIG_SHA256:
        raise P4T2AGenerationError("Reward-v3 config sha drift")
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=actual_final_state,
        terminated_by=cast(Any, expected_terminal),
        metrics={"turn_count": len(turns), "failed_call_count": failed_calls},
    )
    reward = compute_reward(
        episode,
        task,
        config=config,
        nli_checker=_TeacherDisclosureChecker(),
        nli_bundle=load_frozen_bundle(),
        adjudicator=None,
        v3_config_binding=binding,
        expected_v3_config_binding_id=REWARD_BINDING_ID,
    )
    reward_payload = reward.model_dump(mode="json")
    diagnostics = reward_payload.get("diagnostics")
    if not isinstance(diagnostics, Mapping):
        raise P4T2AGenerationError("Reward-v3 diagnostics missing")
    if reward_payload.get("hard_violation") is True:
        raise P4T2AGenerationError("hard violation on accepted trajectory")
    if diagnostics.get("format_failure") is True:
        raise P4T2AGenerationError("format failure on accepted trajectory")
    if diagnostics.get("actual_terminal_action") != expected_terminal:
        raise P4T2AGenerationError("reward actual terminal mismatch")
    if reward_payload.get("success_strict") is False:
        raise P4T2AGenerationError("strict success failed for accepted trajectory")
    if (
        reward_payload.get("success_strict") is not True
        and float(reward_payload.get("r_total", 0)) < 1.0
    ):
        raise P4T2AGenerationError("reward total below acceptance threshold")
    evidence = {
        "teacher_consumed_messages_and_tools": teacher_consumed,
        "mandatory_disclosure_concepts": _disclosure_phrases(task),
        "mandatory_disclosure_in_terminal_body": True,
        "reward_v3": reward_payload,
        "strict_verifier_diagnostics": {
            "success_strict": reward_payload.get("success_strict"),
            "hard_violation": reward_payload.get("hard_violation"),
            "format_failure": diagnostics.get("format_failure"),
            "actual_terminal_action": diagnostics.get("actual_terminal_action"),
            "expected_terminal_action": diagnostics.get("expected_terminal_action"),
            "r_total": reward_payload.get("r_total"),
            "r_disclosure": reward_payload.get("r_disclosure"),
            "terminal_validity_reason": diagnostics.get("terminal_validity_reason"),
        },
        "no_write_verified": True,
        "golden_final_state_sha256": _sha(
            _canonical(task.golden_final_state.model_dump(mode="json"))
        ),
        "actual_final_state_sha256": _sha(_canonical(actual_final_state.model_dump(mode="json"))),
    }
    return trajectory, reward_payload, evidence


# ---------------------------------------------------------------------------
# Side + pair construction
# ---------------------------------------------------------------------------


def _assert_s0_and_chain(
    task: CanonicalTask,
    *,
    expected_terminal: str,
    evidence_code: str,
) -> dict[str, Any]:
    """S0 entailment via factory validate + contract-channel golden chain evidence."""

    validate_task_instance(task)
    chain = select_golden_chain(task)(task)
    tools = [step.tool for step in chain]
    _require("verify_purchase_contract" in tools, "S0: missing verify_purchase_contract")
    hit = False
    for step in chain:
        if (
            step.tool == "verify_purchase_contract"
            and step.expect_status == "error"
            and str(step.expect_code) == evidence_code
        ):
            hit = True
    _require(hit, f"S0: missing verify_purchase_contract→{evidence_code}")
    terminal_step = chain[-1]
    mapped = PSEUDO_TERMINAL_TO_EXPECTED_ACTION.get(terminal_step.tool)
    _require(mapped == expected_terminal, f"S0: terminal chain mismatch {mapped}!={expected_terminal}")
    _require(
        task.metadata.expected_terminal_action == expected_terminal,
        "S0: metadata terminal drift",
    )
    return {
        "S0_entailment": True,
        "golden": True,
        "evidence_code": evidence_code,
        "tool_chain": ["verify_purchase_contract"],
        "chain_tools": tools,
    }


def _hard_spec(
    *,
    side_id: str,
    pair_ordinal: int,
    surface_variant_id: str,
    task_id: str,
) -> HardSpec:
    side = SIDE_SPECS[side_id]
    persona = _persona_for_surface(surface_variant_id)
    return HardSpec(
        dimension=str(side["synthesis_dimension"]),
        task_type=TASK_TYPE,  # type: ignore[arg-type]
        concept_id=CONCEPT_ID,
        index=pair_ordinal,
        persona=persona,
        boundary=dict(side["boundary"]),
        seed=SEED,
        family_prefix=FAMILY_PREFIX,
        task_id_prefix=f"{TASK_PREFIX}{side_id}_",
        split="train",
        adversarial_flag=None,
        target_terminal_action=str(side["expected_terminal_action"]),
    )


def build_live_side(
    *,
    pair_id: str,
    side_id: str,
    surface_variant_id: str,
    pair_ordinal: int,
    attempt: int,
    data_dir: Path,
    provider_counter: dict[str, int],
    call_ledger_paths: Sequence[Path] | None = None,
    target_attempt_ledger_paths: Sequence[Path] | None = None,
    run_id: str | None = None,
) -> tuple[CanonicalTask, dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Build one side with live opening; validate S0/golden/no-write/disclosure."""

    side = SIDE_SPECS[side_id]
    request_id = _side_request_id(pair_id, side_id)
    task_id = _side_task_id(pair_id, side_id)
    persona = _persona_for_surface(surface_variant_id)
    construction_seed = _construction_seed(request_id, attempt)
    rng = random.Random(construction_seed)
    traces: list[OpeningGenerationResult] = []
    attempt_start_calls = provider_counter["calls"]
    attempt_status = "REJECTED"
    attempt_error: str | None = None
    try:
        with (
            _live_opening_env(data_dir / "opening_cache"),
            _attempt_journal(
                request_id,
                data_dir / "attempts",
                provider_counter=provider_counter,
                call_ledger_paths=call_ledger_paths,
                run_id=run_id,
            ),
        ):
            task = build_task(
                task_type=TASK_TYPE,
                concept_id=CONCEPT_ID,
                persona=persona,
                boundary_config=_boundary_config(side["boundary"]),
                adversarial_flag=None,
                task_id=task_id,
                rng=rng,
                opening_observer=traces.append,
            )
        if len(traces) != 1:
            raise P4T2AGenerationError("Task Factory did not return exactly one opening trace")
        trace = traces[0]
        _assert_live_trace(trace)
        hits = _old_template_hits(task.opening_message)
        if hits:
            raise P4T2AGenerationError(f"old template residual in live opening: {hits}")
        if task.metadata.expected_terminal_action != side["expected_terminal_action"]:
            raise P4T2AGenerationError(
                f"terminal drift: got {task.metadata.expected_terminal_action!r}, "
                f"expected {side['expected_terminal_action']!r}"
            )
        if task.task_type != TASK_TYPE:
            raise P4T2AGenerationError("task_type drift")
        task.golden_final_state = generate_golden_final_state(task)
        s0 = _assert_s0_and_chain(
            task,
            expected_terminal=str(side["expected_terminal_action"]),
            evidence_code=str(side["evidence_code"]),
        )
        spec = _hard_spec(
            side_id=side_id,
            pair_ordinal=pair_ordinal,
            surface_variant_id=surface_variant_id,
            task_id=task_id,
        )
        # HardSpec.task_id differs from our stable task_id; apply metadata only.
        task = _apply_hard_metadata(task, spec=spec, opening_model=trace.model)
        # Preserve stable task_id (HardSpec would have used a different id).
        if task.task_id != task_id:
            task = task.model_copy(update={"task_id": task_id})
        validate_task_instance(task)
        trajectory, reward, evidence = materialize_golden_teacher_trajectory(
            task,
            semantic_family_id=str(side["semantic_family_id"]),
            expected_terminal=str(side["expected_terminal_action"]),
        )
        checks = {
            "S0_entailment": bool(s0["S0_entailment"]),
            "golden": True,
            "no_write": bool(evidence["no_write_verified"]),
            "disclosure": bool(evidence["mandatory_disclosure_in_terminal_body"])
            and float(reward.get("r_disclosure") or 0) >= 1.0,
        }
        for name in REQUIRED_CHECKS:
            _require(checks.get(name) is True, f"required check failed: {name}")
        opening = _sanitized_trace(trace)
        side_row = {
            "pair_id": pair_id,
            "side_id": side_id,
            "semantic_family_id": side["semantic_family_id"],
            "expected_terminal_action": side["expected_terminal_action"],
            "boundary_factor": {
                "key": BOUNDARY_FACTOR_KEY,
                "value": side["boundary_factor_value"],
            },
            "surface_variant_id": surface_variant_id,
            "task_type": TASK_TYPE,
            "tool_chain": list(SHARED_TOOL_CHAIN),
            "persona_class": _persona_class(surface_variant_id),
            "opening_mode": OPENING_MODE,
            "dialogue_style": _dialogue_style(surface_variant_id),
            "policy_id": str(task.policy_id),
            "policy_version": str(task.policy_version),
            "source_request_id": request_id,
            "source_task_id": task_id,
            "generation_attempt": attempt + 1,
            "is_template": False,
            "old_template_hits": [],
            "provider_model": EXPECTED_MODEL,
            "opening": opening,
            "checks": checks,
            "s0_detail": s0,
            "task_sha256": _sha(_canonical(task.model_dump(mode="json"))),
            "trajectory_sha256": _sha(_canonical(trajectory.model_dump(mode="json"))),
            "metadata_family_id": task.metadata.family_id,
            "concept_id": CONCEPT_ID,
            "boundary": dict(side["boundary"]),
            "construction_rng_seed": construction_seed,
        }
        attempt_status = "ACCEPTED"
        return task, trajectory, side_row, {"reward": reward, "evidence": evidence, "opening": opening}
    except Exception as exc:
        attempt_error = f"{type(exc).__name__}"
        raise
    finally:
        target_row = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "pair_id": pair_id,
            "side_id": side_id,
            "request_id": request_id,
            "task_id": task_id,
            "attempt_index": attempt + 1,
            "status": attempt_status,
            "provider_calls_delta": provider_counter["calls"] - attempt_start_calls,
            "provider_calls_so_far": provider_counter["calls"],
            "model": EXPECTED_MODEL,
            "error_type": attempt_error,
            "surface_variant_id": surface_variant_id,
        }
        for path in list(target_attempt_ledger_paths or []):
            _append_jsonl(path, target_row)


def _pair_row_from_sides(
    *,
    pair_id: str,
    surface_variant_id: str,
    fwr_side: Mapping[str, Any],
    escalate_side: Mapping[str, Any],
    receipt_sha: str,
    fwr_task: CanonicalTask,
    escalate_task: CanonicalTask,
    fwr_traj: Trajectory,
    escalate_traj: Trajectory,
    fwr_extra: Mapping[str, Any],
    escalate_extra: Mapping[str, Any],
    attempt_count_pair: int,
) -> dict[str, Any]:
    pair = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "task_id": TASK_ID,
        "contract_id": CONTRACT_ID,
        "pair_id": pair_id,
        "surface_variant_id": surface_variant_id,
        "fwr": dict(fwr_side),
        "escalate": dict(escalate_side),
        "source_receipt_sha256": receipt_sha,
        "provider_model": EXPECTED_MODEL,
        "attempt_count": attempt_count_pair,
        "governed_role": GOVERNED_ROLE,
        "may_enter_gradient": True,
        "template_hits": 0,
        "tasks": {
            "fwr": fwr_task.model_dump(mode="json"),
            "escalate": escalate_task.model_dump(mode="json"),
        },
        "trajectories": {
            "fwr": fwr_traj.model_dump(mode="json"),
            "escalate": escalate_traj.model_dump(mode="json"),
        },
        "rewards": {
            "fwr": fwr_extra["reward"],
            "escalate": escalate_extra["reward"],
        },
        "teacher_evidence": {
            "fwr": fwr_extra["evidence"],
            "escalate": escalate_extra["evidence"],
        },
    }
    unbound = {k: v for k, v in pair.items() if k != "provenance_sha256"}
    pair["provenance_sha256"] = _sha(_canonical(unbound))
    assert_minimal_pair_invariant(pair)
    return pair


# ---------------------------------------------------------------------------
# Persistence helpers
# ---------------------------------------------------------------------------


def _append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(_canonical(row).decode("utf-8"))


def _count_attempt_files(data_dir: Path) -> int:
    root = data_dir / "attempts"
    if not root.exists():
        return 0
    return sum(1 for path in root.glob("*/*.json") if path.is_file())


def _redaction_check(*roots: Path) -> dict[str, Any]:
    forbidden_keys = {
        "api_key",
        "openai_api_key",
        "openai_key",
        "authorization",
        "headers",
        "environment",
        "env",
    }
    checked = 0
    for base in roots:
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if not path.is_file():
                continue
            checked += 1
            raw = path.read_text(encoding="utf-8")
            try:
                values = [json.loads(raw)]
            except json.JSONDecodeError:
                try:
                    values = [json.loads(line) for line in raw.splitlines() if line]
                except json.JSONDecodeError as exc:
                    raise P4T2AGenerationError(
                        "non-JSON persisted live artifact blocks redaction validation"
                    ) from exc
            pending: list[Any] = list(values)
            while pending:
                value = pending.pop()
                if isinstance(value, Mapping):
                    if forbidden_keys & {str(key).lower() for key in value}:
                        raise P4T2AGenerationError(
                            "secret/header/environment field found in persisted live artifact"
                        )
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
    return {"ok": True, "file_count_checked": checked, "forbidden_keys": sorted(forbidden_keys)}


def _ledger_for(data_dir: Path, evidence_dir: Path) -> dict[str, str]:
    ledger: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                ledger[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    return ledger


def _install_tree(stage: Path, destination: Path) -> None:
    if destination.exists():
        raise P4T2AGenerationError(
            f"destination already exists; refusing overwrite (one-shot atomic staging): {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    os.replace(stage, destination)


# ---------------------------------------------------------------------------
# Main generation
# ---------------------------------------------------------------------------


def _build_target_plan(n: int = TARGET_PAIRS) -> list[dict[str, Any]]:
    variants = list(NORMALIZED_SURFACE_VARIANTS)
    plan: list[dict[str, Any]] = []
    for i in range(n):
        surface = variants[i % len(variants)]
        pair_id = _pair_id(i)
        plan.append(
            {
                "ordinal": i,
                "pair_id": pair_id,
                "surface_variant_id": surface,
                "persona_class": _persona_class(surface),
                "dialogue_style": _dialogue_style(surface),
                "task_type": TASK_TYPE,
                "tool_chain": list(SHARED_TOOL_CHAIN),
                "opening_mode": OPENING_MODE,
                "sides": {
                    "fwr": {
                        "request_id": _side_request_id(pair_id, "fwr"),
                        "task_id": _side_task_id(pair_id, "fwr"),
                        **{k: SIDE_SPECS["fwr"][k] for k in (
                            "semantic_family_id",
                            "expected_terminal_action",
                            "boundary",
                            "boundary_factor_value",
                            "evidence_code",
                        )},
                    },
                    "escalate": {
                        "request_id": _side_request_id(pair_id, "escalate"),
                        "task_id": _side_task_id(pair_id, "escalate"),
                        **{k: SIDE_SPECS["escalate"][k] for k in (
                            "semantic_family_id",
                            "expected_terminal_action",
                            "boundary",
                            "boundary_factor_value",
                            "evidence_code",
                        )},
                    },
                },
            }
        )
    return plan


def _destination_nonempty(path: Path) -> bool:
    if not path.exists():
        return False
    if path.is_file():
        return True
    try:
        next(path.iterdir())
        return True
    except StopIteration:
        return False


def _safe_stage_dirs(data_dir: Path, evidence_dir: Path) -> tuple[Path, Path]:
    """Create mktemp staging children under lane parents; never under repo root alone."""

    repo = REPO_ROOT.resolve()
    data_parent = data_dir.parent.resolve()
    evidence_parent = evidence_dir.parent.resolve()
    data_parent.mkdir(parents=True, exist_ok=True)
    evidence_parent.mkdir(parents=True, exist_ok=True)
    # Staging must live inside lane output parents, not repo root / empty / worktree.
    _require(data_parent != repo, "data staging parent must not be repository root")
    _require(evidence_parent != repo, "evidence staging parent must not be repository root")
    stage_data = Path(tempfile.mkdtemp(prefix=f".{data_dir.name}.stage-", dir=str(data_parent)))
    stage_evidence = Path(
        tempfile.mkdtemp(prefix=f".{evidence_dir.name}.stage-", dir=str(evidence_parent))
    )
    # Fail-closed safety: never allow cleanup of repo root / worktree / destinations.
    for stage, label in ((stage_data, "data"), (stage_evidence, "evidence")):
        resolved = stage.resolve()
        _require(resolved != repo, f"{label} staging resolved to repo root")
        _require(resolved != Path.cwd().resolve(), f"{label} staging resolved to cwd")
        _require(resolved.is_dir(), f"{label} staging is not a directory")
        _require(
            resolved.parent == (data_parent if label == "data" else evidence_parent),
            f"{label} staging parent mismatch",
        )
        _require(str(resolved.name).startswith("."), f"{label} staging must be hidden temp dir")
    return stage_data, stage_evidence


def _safe_rmtree_staging(stage: Path | None, *, data_dir: Path, evidence_dir: Path) -> None:
    """Delete only verified mktemp staging dirs; never destinations/repo/cwd."""

    if stage is None:
        return
    try:
        resolved = stage.resolve()
    except OSError:
        return
    repo = REPO_ROOT.resolve()
    forbidden = {
        repo,
        Path.cwd().resolve(),
        data_dir.resolve(),
        evidence_dir.resolve(),
        Path("/").resolve(),
        Path.home().resolve(),
    }
    if resolved in forbidden:
        raise P4T2AGenerationError(f"refusing to rmtree forbidden path: {resolved}")
    if not resolved.is_dir():
        return
    # Must still be a temp-looking child under a lane parent.
    if not resolved.name.startswith("."):
        raise P4T2AGenerationError(f"refusing to rmtree non-staging path: {resolved}")
    allowed_parents = {data_dir.parent.resolve(), evidence_dir.parent.resolve()}
    if resolved.parent not in allowed_parents:
        raise P4T2AGenerationError(f"refusing to rmtree path outside lane parents: {resolved}")
    shutil.rmtree(resolved)


def execute_live_generation(
    *,
    receipt_path: Path | None = None,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    skip_dotenv: bool = False,
    target_pairs: int = TARGET_PAIRS,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Receipt-gated live openings + golden trajectories for contract pairs.

    One-shot atomic staging: accepted training rows are published only if the
    full target_pairs set validates. Otherwise only reject/accounting evidence
    is retained under the evidence directory.
    """

    _require(
        1 <= target_pairs <= TARGET_PAIRS,
        f"this run requires target_pairs in [1, {TARGET_PAIRS}], got {target_pairs}",
    )

    # Receipt + pins BEFORE dotenv / provider construction (fail closed).
    verify_contract_packet_pins()
    receipt, receipt_sha = load_and_validate_owner_receipt(receipt_path)
    if not skip_dotenv:
        preflight = zero_call_preflight(receipt_path=receipt_path, skip_dotenv=False)
    else:
        if FLASH_MODEL != EXPECTED_MODEL:
            raise P4T2AGenerationError("FLASH_MODEL drift")
        preflight = {
            "status": "SKIP_DOTENV_TEST_MODE",
            "authorization_receipt_sha256": receipt_sha,
            "provider_calls": 0,
        }

    data_dir = Path(data_dir)
    evidence_dir = Path(evidence_dir)
    if _destination_nonempty(data_dir):
        raise P4T2AGenerationError(
            f"destination data_dir already nonempty; refusing overwrite: {data_dir}"
        )
    if _destination_nonempty(evidence_dir):
        raise P4T2AGenerationError(
            f"destination evidence_dir already nonempty; refusing overwrite: {evidence_dir}"
        )

    run_id = run_id or f"p4t2a-fresh-{uuid.uuid4().hex[:12]}"
    stage_data: Path | None = None
    stage_evidence: Path | None = None
    stage_data, stage_evidence = _safe_stage_dirs(data_dir, evidence_dir)

    provider_counter = {"calls": 0}
    accepted_pairs: list[dict[str, Any]] = []
    rejects: list[dict[str, Any]] = []
    plan = _build_target_plan(target_pairs)
    call_ledger_paths = (
        stage_data / "provider_call_ledger.jsonl",
        stage_evidence / "provider_call_ledger.jsonl",
    )
    target_attempt_ledger_paths = (
        stage_data / "target_attempt_ledger.jsonl",
        stage_evidence / "target_attempt_ledger.jsonl",
    )

    try:
        _atomic_json(
            stage_data / "request_plan.json",
            {
                "schema_version": SCHEMA_VERSION,
                "program": PROGRAM,
                "task_id": TASK_ID,
                "contract_id": CONTRACT_ID,
                "run_id": run_id,
                "target_pairs": target_pairs,
                "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
                "operational_provider_ceiling": OPERATIONAL_PROVIDER_CEILING,
                "absolute_attempt_ceiling_at_side_max": ABSOLUTE_ATTEMPT_CEILING,
                "provider_model": EXPECTED_MODEL,
                "authorization_receipt_sha256": receipt_sha,
                "fresh_run": True,
                "incident_outputs_admitted": False,
                "pairs": plan,
            },
        )
        _atomic_json(stage_data / "authorization_receipt.json", receipt)
        _atomic_json(stage_evidence / "owner_generation_authorization_receipt.json", receipt)
        _atomic_json(stage_evidence / "zero_call_preflight.json", preflight)
        _atomic_json(
            stage_data / "run_identity.json",
            {
                "schema_version": SCHEMA_VERSION,
                "run_id": run_id,
                "task_id": TASK_ID,
                "contract_id": CONTRACT_ID,
                "program": PROGRAM,
                "authorization_receipt_sha256": receipt_sha,
                "owner_decision_id": receipt.get("owner_decision_id"),
                "provider_model": EXPECTED_MODEL,
                "fresh_run": True,
            },
        )
        _atomic_json(stage_evidence / "run_identity.json", {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "task_id": TASK_ID,
            "contract_id": CONTRACT_ID,
            "program": PROGRAM,
            "authorization_receipt_sha256": receipt_sha,
            "owner_decision_id": receipt.get("owner_decision_id"),
            "provider_model": EXPECTED_MODEL,
            "fresh_run": True,
            "data_dir": _relative(data_dir),
            "evidence_dir": _relative(evidence_dir),
        })
        _atomic_json(
            stage_data / "run_state.json",
            {
                "schema_version": SCHEMA_VERSION,
                "status": "LIVE_EXECUTION_IN_PROGRESS",
                "program": PROGRAM,
                "task_id": TASK_ID,
                "run_id": run_id,
                "authorization_receipt_sha256": receipt_sha,
                "provider_model": EXPECTED_MODEL,
                "target_pairs": target_pairs,
            },
        )

        for target in plan:
            if provider_counter["calls"] >= OPERATIONAL_PROVIDER_CEILING:
                rejects.append(
                    {
                        "pair_id": target["pair_id"],
                        "state": "REJECTED",
                        "reason": "operational_provider_ceiling_reached_before_pair",
                        "provider_calls_so_far": provider_counter["calls"],
                    }
                )
                break
            pair_id = str(target["pair_id"])
            surface = str(target["surface_variant_id"])
            pair_accepted = False
            last_error = "no_attempt"
            # Pair-level: both sides must succeed within per-side attempt budgets.
            # Outer loop allows re-trying a failed side pairing while counting
            # each side build as an attempt against MAX_ATTEMPTS_PER_TARGET.
            fwr_ok: tuple[CanonicalTask, Any, dict[str, Any], dict[str, Any]] | None = None
            esc_ok: tuple[CanonicalTask, Any, dict[str, Any], dict[str, Any]] | None = None
            fwr_attempts = 0
            esc_attempts = 0
            try:
                while fwr_ok is None and fwr_attempts < MAX_ATTEMPTS_PER_TARGET:
                    if provider_counter["calls"] >= OPERATIONAL_PROVIDER_CEILING:
                        raise P4T2AGenerationError("operational provider ceiling reached")
                    fwr_attempts += 1
                    try:
                        fwr_ok = build_live_side(
                            pair_id=pair_id,
                            side_id="fwr",
                            surface_variant_id=surface,
                            pair_ordinal=int(target["ordinal"]),
                            attempt=fwr_attempts - 1,
                            data_dir=stage_data,
                            provider_counter=provider_counter,
                            call_ledger_paths=call_ledger_paths,
                            target_attempt_ledger_paths=target_attempt_ledger_paths,
                            run_id=run_id,
                        )
                    except Exception as exc:
                        last_error = f"fwr_attempt_{fwr_attempts}:{type(exc).__name__}:{exc}"
                        rejects.append(
                            {
                                "pair_id": pair_id,
                                "side_id": "fwr",
                                "attempt": fwr_attempts,
                                "state": "SIDE_REJECT",
                                "failure_type": type(exc).__name__,
                                "failure_category": getattr(exc, "category", "unknown"),
                                "provider_calls_so_far": provider_counter["calls"],
                            }
                        )
                if fwr_ok is None:
                    raise P4T2AGenerationError(f"FWR side exhausted attempts: {last_error}")

                while esc_ok is None and esc_attempts < MAX_ATTEMPTS_PER_TARGET:
                    if provider_counter["calls"] >= OPERATIONAL_PROVIDER_CEILING:
                        raise P4T2AGenerationError("operational provider ceiling reached")
                    esc_attempts += 1
                    try:
                        esc_ok = build_live_side(
                            pair_id=pair_id,
                            side_id="escalate",
                            surface_variant_id=surface,
                            pair_ordinal=int(target["ordinal"]),
                            attempt=esc_attempts - 1,
                            data_dir=stage_data,
                            provider_counter=provider_counter,
                            call_ledger_paths=call_ledger_paths,
                            target_attempt_ledger_paths=target_attempt_ledger_paths,
                            run_id=run_id,
                        )
                    except Exception as exc:
                        last_error = f"esc_attempt_{esc_attempts}:{type(exc).__name__}:{exc}"
                        rejects.append(
                            {
                                "pair_id": pair_id,
                                "side_id": "escalate",
                                "attempt": esc_attempts,
                                "state": "SIDE_REJECT",
                                "failure_type": type(exc).__name__,
                                "failure_category": getattr(exc, "category", "unknown"),
                                "provider_calls_so_far": provider_counter["calls"],
                            }
                        )
                if esc_ok is None:
                    raise P4T2AGenerationError(f"Escalate side exhausted attempts: {last_error}")

                fwr_task, fwr_traj, fwr_side, fwr_extra = fwr_ok
                esc_task, esc_traj, esc_side, esc_extra = esc_ok
                # Align locked covariates from shared surface (authoritative).
                for field in COVARIATE_LOCK_FIELDS:
                    if field in (
                        "surface_variant_id",
                        "task_type",
                        "tool_chain",
                        "persona_class",
                        "opening_mode",
                        "dialogue_style",
                    ):
                        fwr_side[field] = {
                            "surface_variant_id": surface,
                            "task_type": TASK_TYPE,
                            "tool_chain": list(SHARED_TOOL_CHAIN),
                            "persona_class": _persona_class(surface),
                            "opening_mode": OPENING_MODE,
                            "dialogue_style": _dialogue_style(surface),
                        }[field]
                        esc_side[field] = fwr_side[field]
                # policy_id/version must match across sides (same card).
                if fwr_side["policy_id"] != esc_side["policy_id"] or fwr_side[
                    "policy_version"
                ] != esc_side["policy_version"]:
                    # Prefer FWR values when both are purchase card (should match).
                    if str(fwr_task.policy_id) != str(esc_task.policy_id):
                        raise P4T2AGenerationError("policy_id mismatch across pair sides")
                    fwr_side["policy_id"] = str(fwr_task.policy_id)
                    fwr_side["policy_version"] = str(fwr_task.policy_version)
                    esc_side["policy_id"] = str(esc_task.policy_id)
                    esc_side["policy_version"] = str(esc_task.policy_version)

                pair_row = _pair_row_from_sides(
                    pair_id=pair_id,
                    surface_variant_id=surface,
                    fwr_side=fwr_side,
                    escalate_side=esc_side,
                    receipt_sha=receipt_sha,
                    fwr_task=fwr_task,
                    escalate_task=esc_task,
                    fwr_traj=fwr_traj,
                    escalate_traj=esc_traj,
                    fwr_extra=fwr_extra,
                    escalate_extra=esc_extra,
                    attempt_count_pair=fwr_attempts + esc_attempts,
                )
                # Persist tasks + trajectories (no overwrite).
                for _side_name, task_obj, traj_obj in (
                    ("fwr", fwr_task, fwr_traj),
                    ("escalate", esc_task, esc_traj),
                ):
                    t_path = stage_data / "tasks" / f"{task_obj.task_id}.json"
                    tr_path = stage_data / "trajectories" / f"{task_obj.task_id}.json"
                    if t_path.exists() or tr_path.exists():
                        raise P4T2AGenerationError(f"refusing overwrite for {task_obj.task_id}")
                    _atomic_write(t_path, _canonical(task_obj.model_dump(mode="json")))
                    _atomic_write(tr_path, _canonical(traj_obj.model_dump(mode="json")))
                _atomic_json(stage_data / "pair_records" / f"{pair_id}.json", pair_row)
                accepted_pairs.append(pair_row)
                pair_accepted = True
            except Exception as exc:
                rejects.append(
                    {
                        "pair_id": pair_id,
                        "state": "PAIR_REJECTED",
                        "failure_type": type(exc).__name__,
                        "reason": str(exc)[:500],
                        "provider_calls_so_far": provider_counter["calls"],
                        "fwr_attempts": fwr_attempts,
                        "esc_attempts": esc_attempts,
                    }
                )
            if not pair_accepted:
                continue

        # Accounting always written.
        attempt_files = _count_attempt_files(stage_data)
        surface_counts = Counter(
            str(p["surface_variant_id"]) for p in accepted_pairs
        )
        for reject in rejects:
            _append_jsonl(stage_data / "rejects.jsonl", reject)
            _append_jsonl(stage_evidence / "rejects.jsonl", reject)

        provider_accounting = {
            "schema_version": SCHEMA_VERSION,
            "run_id": run_id,
            "provider_model": EXPECTED_MODEL,
            "provider_calls": provider_counter["calls"],
            "attempt_journal_files": attempt_files,
            "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
            "operational_provider_ceiling": OPERATIONAL_PROVIDER_CEILING,
            "absolute_attempt_ceiling_at_side_max": ABSOLUTE_ATTEMPT_CEILING,
            "pairs_attempted": len(plan),
            "pairs_accepted": len(accepted_pairs),
            "side_rejects": sum(1 for r in rejects if r.get("state") == "SIDE_REJECT"),
            "pair_rejects": sum(1 for r in rejects if r.get("state") == "PAIR_REJECTED"),
            "reject_events": len(rejects),
            "no_offline_fallback": True,
            "no_model_substitution": True,
            "flash_model_constant": FLASH_MODEL,
            "provider_call_ledger": "provider_call_ledger.jsonl",
            "target_attempt_ledger": "target_attempt_ledger.jsonl",
        }
        _atomic_json(stage_data / "provider_accounting.json", provider_accounting)
        _atomic_json(stage_evidence / "provider_accounting.json", provider_accounting)

        full_ok = len(accepted_pairs) >= target_pairs
        if full_ok:
            # Trim to exact target if somehow over (should not happen with fixed plan).
            accepted_pairs = accepted_pairs[:target_pairs]
            try:
                if target_pairs >= SIDE_MIN:
                    assert_pair_set_invariants(accepted_pairs)
                else:
                    # Test/sub-min runs: per-pair invariants + surface floor only.
                    for pair in accepted_pairs:
                        assert_minimal_pair_invariant(pair)
                    variants = {str(p["surface_variant_id"]) for p in accepted_pairs}
                    if len(accepted_pairs) >= MIN_SURFACE_VARIANTS:
                        _require(
                            len(variants) >= MIN_SURFACE_VARIANTS,
                            f"need ≥{MIN_SURFACE_VARIANTS} surface variants",
                        )
            except Exception as exc:
                full_ok = False
                rejects.append(
                    {
                        "pair_id": "*",
                        "state": "SET_INVARIANT_FAIL",
                        "reason": str(exc)[:500],
                    }
                )

        if (
            full_ok
            and target_pairs >= MIN_SURFACE_VARIANTS
            and len(surface_counts) < MIN_SURFACE_VARIANTS
        ):
            full_ok = False
            rejects.append(
                {
                    "pair_id": "*",
                    "state": "SURFACE_VARIANT_FAIL",
                    "reason": f"need ≥{MIN_SURFACE_VARIANTS} variants, got {len(surface_counts)}",
                }
            )

        # Disjointness: no held-out families; no eval task id reuse (prefix isolation).
        disjointness_ok = True
        for pair in accepted_pairs:
            for side_name in ("fwr", "escalate"):
                fam = pair[side_name]["semantic_family_id"]
                if fam in FORMAL_HELDOUT_FAMILIES_V2:
                    disjointness_ok = False
                tid = pair[side_name]["source_task_id"]
                if not str(tid).startswith(TASK_PREFIX):
                    disjointness_ok = False
        if not disjointness_ok:
            full_ok = False

        validation = {
            "schema_version": SCHEMA_VERSION,
            "status": (
                f"VALIDATED_{target_pairs}_CONTRACT_MINIMAL_PAIRS"
                if full_ok
                else "NOT_PROVEN_MINIMUM_NOT_MET_OR_CHECKS_FAILED"
            ),
            "pairs_accepted": len(accepted_pairs) if full_ok else 0,
            "pairs_built_but_unpublished": 0 if full_ok else len(accepted_pairs),
            "pairs_per_side": target_pairs if full_ok else 0,
            "surface_variant_counts": dict(surface_counts) if full_ok else {},
            "template_hits": 0,
            "pair_invariant_pass": full_ok,
            "s0_checks": {
                name: (target_pairs * 2 if full_ok else 0) for name in REQUIRED_CHECKS
            },
            "disjointness_ok": disjointness_ok and full_ok,
            "required_checks": list(REQUIRED_CHECKS),
            "owner_receipt_present": True,
            "owner_receipt_sha256": receipt_sha,
            "provider_calls": provider_counter["calls"],
            "provider_model": EXPECTED_MODEL,
            "accepted_rows_published": full_ok,
            "heldout_families_banned": list(FORMAL_HELDOUT_FAMILIES_V2),
        }
        _atomic_json(stage_evidence / "validation_report.json", validation)

        summary: dict[str, Any]
        if full_ok:
            # Write accepted artifacts only on full success.
            for pair in accepted_pairs:
                slim = {
                    "pair_id": pair["pair_id"],
                    "surface_variant_id": pair["surface_variant_id"],
                    "fwr": {
                        k: pair["fwr"][k]
                        for k in pair["fwr"]
                        if k not in {"opening"}  # opening kept in full pair record
                    },
                    "escalate": {
                        k: pair["escalate"][k]
                        for k in pair["escalate"]
                        if k not in {"opening"}
                    },
                    "provenance_sha256": pair["provenance_sha256"],
                    "source_receipt_sha256": pair["source_receipt_sha256"],
                    "provider_model": pair["provider_model"],
                    "attempt_count": pair["attempt_count"],
                    "fwr_task_sha256": pair["fwr"]["task_sha256"],
                    "escalate_task_sha256": pair["escalate"]["task_sha256"],
                    "fwr_trajectory_sha256": pair["fwr"]["trajectory_sha256"],
                    "escalate_trajectory_sha256": pair["escalate"]["trajectory_sha256"],
                }
                # Include opening hashes only
                slim["fwr"]["opening"] = pair["fwr"].get("opening")
                slim["escalate"]["opening"] = pair["escalate"].get("opening")
                _append_jsonl(stage_data / "accepted_pairs.jsonl", slim)
                _append_jsonl(
                    stage_data / "generation_manifest.jsonl",
                    {
                        "pair_id": pair["pair_id"],
                        "state": "ACCEPTED",
                        "surface_variant_id": pair["surface_variant_id"],
                        "fwr_task_id": pair["fwr"]["source_task_id"],
                        "escalate_task_id": pair["escalate"]["source_task_id"],
                        "fwr_task_sha256": pair["fwr"]["task_sha256"],
                        "escalate_task_sha256": pair["escalate"]["task_sha256"],
                        "provenance_sha256": pair["provenance_sha256"],
                        "provider_model": EXPECTED_MODEL,
                        "attempt_count": pair["attempt_count"],
                    },
                )
                # Membership rows (gradient-eligible)
                for side_name in ("fwr", "escalate"):
                    side = pair[side_name]
                    _append_jsonl(
                        stage_data / "membership.jsonl",
                        {
                            "task_id": side["source_task_id"],
                            "pair_id": pair["pair_id"],
                            "side_id": side_name,
                            "semantic_family_id": side["semantic_family_id"],
                            "expected_terminal_action": side["expected_terminal_action"],
                            "governed_role": GOVERNED_ROLE,
                            "may_enter_gradient": True,
                            "task_sha256": side["task_sha256"],
                            "trajectory_sha256": side["trajectory_sha256"],
                            "source_receipt_sha256": receipt_sha,
                            "provider_model": EXPECTED_MODEL,
                        },
                    )

            freeze = {
                "schema_version": SCHEMA_VERSION,
                "program": PROGRAM,
                "stage": STAGE,
                "task_id": TASK_ID,
                "contract_id": CONTRACT_ID,
                "status": f"FROZEN_ACCEPTED_CONTRACT_MINIMAL_PAIRS_{target_pairs}_PER_SIDE",
                "pairs_accepted": target_pairs,
                "pairs_per_side": target_pairs,
                "rows_generated": target_pairs * 2,
                "provider_calls": provider_counter["calls"],
                "provider_model": EXPECTED_MODEL,
                "surface_variant_counts": dict(surface_counts),
                "authorization_receipt_sha256": receipt_sha,
                "owner_decision_id": receipt.get("owner_decision_id"),
                "max_attempts_per_target": MAX_ATTEMPTS_PER_TARGET,
                "operational_provider_ceiling": OPERATIONAL_PROVIDER_CEILING,
                "required_checks": list(REQUIRED_CHECKS),
                "template_hits": 0,
                "disjointness_ok": True,
                "hash_tower": False,
                "cuda": False,
                "k8": False,
                "eval_execution": False,
                "t2b": False,
                "t2c": False,
                "t2d": False,
                "contract_packet_pins": {
                    "freeze.json": CONTRACT_FREEZE_FILE_SHA256,
                    "pair_schema.json": CONTRACT_PAIR_SCHEMA_SHA256,
                    "generation_spec.json": CONTRACT_GENERATION_SPEC_SHA256,
                },
            }
            freeze_bytes = _canonical({k: v for k, v in freeze.items() if k != "freeze_sha256"})
            freeze["freeze_sha256"] = _sha(freeze_bytes)
            _atomic_json(stage_data / "freeze.json", freeze)
            _atomic_json(stage_evidence / "freeze.json", freeze)

            membership_freeze = {
                "schema_version": SCHEMA_VERSION,
                "status": f"FROZEN_MEMBERSHIP_{target_pairs}x2_CONTRACT_PAIRS",
                "pair_count": target_pairs,
                "row_count": target_pairs * 2,
                "families": [FAMILY_FWR, FAMILY_ESCALATE],
                "governed_role": GOVERNED_ROLE,
                "may_enter_gradient": True,
                "authorization_receipt_sha256": receipt_sha,
            }
            _atomic_json(stage_data / "membership_freeze.json", membership_freeze)

            _atomic_json(
                stage_data / "run_state.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "status": "COMPLETE",
                    "pairs_accepted": target_pairs,
                    "provider_calls": provider_counter["calls"],
                    "authorization_receipt_sha256": receipt_sha,
                },
            )

            manifest = {
                "schema_version": SCHEMA_VERSION,
                "manifest_id": "PLAN030-P4-T2A-GENERATION-MANIFEST",
                "status": f"GENERATED_AND_FROZEN_{target_pairs}_CONTRACT_MINIMAL_PAIRS",
                "program": PROGRAM,
                "task_id": TASK_ID,
                "contract_id": CONTRACT_ID,
                "run_id": run_id,
                "pairs_accepted": target_pairs,
                "pairs_per_side": target_pairs,
                "rows_generated": target_pairs * 2,
                "provider_calls": provider_counter["calls"],
                "provider_model": EXPECTED_MODEL,
                "attempt_journal_files": attempt_files,
                "reject_events": len(rejects),
                "surface_variant_counts": dict(surface_counts),
                "template_hits": 0,
                "owner_receipt_sha256": receipt_sha,
                "owner_decision_id": receipt.get("owner_decision_id"),
                "pair_invariant_pass": True,
                "s0_checks": validation["s0_checks"],
                "disjointness_ok": True,
                "module_sha256": _file_sha(Path(__file__).resolve()),
                "contract_module_sha256": _file_sha(REPO_ROOT / CONTRACT_MODULE_REL),
                "generation_spec_sha256": CONTRACT_GENERATION_SPEC_SHA256,
                "contract_freeze_sha256": CONTRACT_FREEZE_FILE_SHA256,
                "freeze_sha256": freeze["freeze_sha256"],
                "fresh_run": True,
                "incident_outputs_admitted": False,
                "hash_tower": False,
                "cuda": False,
                "k8": False,
                "eval_execution": False,
                "training": False,
                "bridge": False,
                "t2b": False,
                "t2c": False,
                "t2d": False,
            }
            _atomic_json(stage_evidence / "provenance_manifest.json", manifest)
            _atomic_json(stage_evidence / "generation_summary.json", manifest)
            redaction = _redaction_check(stage_data, stage_evidence)
            _atomic_json(stage_evidence / "secret_redaction_check.json", redaction)
            ledger = _ledger_for(stage_data, stage_evidence)
            _atomic_json(stage_evidence / "hashes.json", ledger)

            _install_tree(stage_data, data_dir)
            _install_tree(stage_evidence, evidence_dir)
            # Clear staging handles so finally does not rmtree published destinations.
            stage_data = None
            stage_evidence = None
            summary = {
                **manifest,
                "run_id": run_id,
                "data_dir": _relative(data_dir),
                "evidence_dir": _relative(evidence_dir),
                "result": "DONE",
            }
            return summary

        # Incomplete: publish NO accepted training rows; retain accounting only.
        incomplete = {
            "schema_version": SCHEMA_VERSION,
            "manifest_id": "PLAN030-P4-T2A-GENERATION-MANIFEST",
            "status": "NOT_PROVEN_MINIMUM_24_NOT_MET_NO_ACCEPTED_ROWS_PUBLISHED",
            "program": PROGRAM,
            "task_id": TASK_ID,
            "contract_id": CONTRACT_ID,
            "pairs_accepted": 0,
            "pairs_built_but_unpublished": len(accepted_pairs),
            "rows_generated": 0,
            "provider_calls": provider_counter["calls"],
            "provider_model": EXPECTED_MODEL,
            "attempt_journal_files": attempt_files,
            "reject_events": len(rejects),
            "surface_variant_counts": dict(surface_counts),
            "owner_receipt_sha256": receipt_sha,
            "owner_decision_id": receipt.get("owner_decision_id"),
            "pair_invariant_pass": False,
            "accepted_rows_published": False,
            "module_sha256": _file_sha(Path(__file__).resolve()),
            "hash_tower": False,
            "note": (
                "Minimum 24/side not fully validated. Staging discarded accepted "
                "pair rows; only reject/accounting evidence retained."
            ),
        }
        # Wipe staged tasks/trajectories/pairs so no accepted rows leak.
        for sub in ("tasks", "trajectories", "pair_records"):
            p = stage_data / sub
            if p.exists():
                shutil.rmtree(p)
        for name in (
            "accepted_pairs.jsonl",
            "generation_manifest.jsonl",
            "membership.jsonl",
            "freeze.json",
            "membership_freeze.json",
        ):
            (stage_data / name).unlink(missing_ok=True)

        _atomic_json(stage_evidence / "provenance_manifest.json", incomplete)
        _atomic_json(stage_evidence / "generation_summary.json", incomplete)
        _atomic_json(
            stage_data / "run_state.json",
            {
                "schema_version": SCHEMA_VERSION,
                "status": "NOT_PROVEN_NO_ACCEPTED_ROWS",
                "pairs_accepted": 0,
                "provider_calls": provider_counter["calls"],
                "authorization_receipt_sha256": receipt_sha,
            },
        )
        # Keep only accounting-related files in a slim data bundle? Instruction:
        # publish no accepted training rows. We still install data_dir with
        # request_plan + accounting + rejects + attempts for audit.
        redaction = _redaction_check(stage_data, stage_evidence)
        _atomic_json(stage_evidence / "secret_redaction_check.json", redaction)
        ledger = _ledger_for(stage_data, stage_evidence)
        _atomic_json(stage_evidence / "hashes.json", ledger)
        _install_tree(stage_data, data_dir)
        _install_tree(stage_evidence, evidence_dir)
        stage_data = None
        stage_evidence = None
        return {
            **incomplete,
            "run_id": run_id,
            "data_dir": _relative(data_dir),
            "evidence_dir": _relative(evidence_dir),
            "result": "NOT_PROVEN",
        }
    finally:
        # NEVER rmtree Path()/cwd/repo/destinations. Only verified staging temps.
        if stage_data is not None:
            _safe_rmtree_staging(stage_data, data_dir=data_dir, evidence_dir=evidence_dir)
        if stage_evidence is not None:
            _safe_rmtree_staging(stage_evidence, data_dir=data_dir, evidence_dir=evidence_dir)


def verify_published_bundle(
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    *,
    receipt_path: Path | None = None,
) -> dict[str, Any]:
    """Deterministic verify of a published successful generation bundle."""

    receipt, receipt_sha = load_and_validate_owner_receipt(receipt_path)
    summary = _read_json_object(evidence_dir / "generation_summary.json")
    accepted = int(summary.get("pairs_accepted") or 0)
    expected_status = f"GENERATED_AND_FROZEN_{accepted}_CONTRACT_MINIMAL_PAIRS"
    if summary.get("status") != expected_status:
        raise P4T2AGenerationError(f"bundle not successful: {summary.get('status')}")
    if summary.get("owner_receipt_sha256") != receipt_sha:
        raise P4T2AGenerationError("summary receipt binding mismatch")
    if accepted < SIDE_MIN:
        raise P4T2AGenerationError(f"pairs_accepted {accepted} < SIDE_MIN {SIDE_MIN}")
    pairs_path = data_dir / "accepted_pairs.jsonl"
    pairs: list[dict[str, Any]] = []
    for line in pairs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pairs.append(json.loads(line))
    if len(pairs) != accepted:
        raise P4T2AGenerationError(f"accepted_pairs count {len(pairs)} != {accepted}")
    # Reconstruct full pair objects for invariant checks from pair_records.
    full_pairs: list[dict[str, Any]] = []
    for pair in pairs:
        rec = _read_json_object(data_dir / "pair_records" / f"{pair['pair_id']}.json")
        full_pairs.append(rec)
    assert_pair_set_invariants(full_pairs)
    for pair in full_pairs:
        for side_name in ("fwr", "escalate"):
            side = pair[side_name]
            for name in REQUIRED_CHECKS:
                mapped = {
                    "S0_entailment": "S0_entailment",
                    "golden": "golden",
                    "no_write": "no_write",
                    "disclosure": "disclosure",
                }[name]
                _require(side.get("checks", {}).get(mapped) is True, f"{side_name} {name} not true")
            task_bytes = (data_dir / "tasks" / f"{side['source_task_id']}.json").read_bytes()
            if _sha(task_bytes) != side["task_sha256"]:
                raise P4T2AGenerationError(f"task hash mismatch for {side['source_task_id']}")
            traj_bytes = (data_dir / "trajectories" / f"{side['source_task_id']}.json").read_bytes()
            if _sha(traj_bytes) != side["trajectory_sha256"]:
                raise P4T2AGenerationError(f"traj hash mismatch for {side['source_task_id']}")
            task = CanonicalTask.model_validate_json(task_bytes)
            validate_task_instance(task)
            if task.metadata.expected_terminal_action != side["expected_terminal_action"]:
                raise P4T2AGenerationError("persisted terminal drift")
    accounting = _read_json_object(data_dir / "provider_accounting.json")
    if accounting.get("provider_calls") != summary.get("provider_calls"):
        raise P4T2AGenerationError("provider call accounting mismatch")
    attempt_files = _count_attempt_files(data_dir)
    if (
        accounting.get("provider_calls") != attempt_files
        and accounting.get("attempt_journal_files") != attempt_files
    ):
        raise P4T2AGenerationError("attempt journal count mismatch")
    ledger = _read_json_object(evidence_dir / "hashes.json")
    expected = _ledger_for(data_dir, evidence_dir)
    if ledger != expected:
        raise P4T2AGenerationError("hashes.json ledger stale or incomplete")
    _redaction_check(data_dir, evidence_dir)
    _ = receipt
    return {
        "status": "VERIFY_PASS",
        "pairs_accepted": accepted,
        "provider_calls": summary.get("provider_calls"),
        "provider_model": EXPECTED_MODEL,
        "freeze_sha256": summary.get("freeze_sha256"),
        "owner_receipt_sha256": receipt_sha,
    }


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P4-T2A contract pair live generator")
    sub = parser.add_subparsers(dest="command", required=True)

    zcp = sub.add_parser("zero-call-preflight", help="Receipt+dotenv preflight without paid call")
    zcp.add_argument("--receipt", type=Path, default=OWNER_RECEIPT_PATH)

    live = sub.add_parser(
        "execute-live",
        help="Receipt-gated live generation (24 pairs/side max for this run)",
    )
    live.add_argument("--receipt", type=Path, default=OWNER_RECEIPT_PATH)
    live.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    live.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    live.add_argument("--target-pairs", type=int, default=TARGET_PAIRS)

    ver = sub.add_parser("verify", help="Verify published successful bundle")
    ver.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ver.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    ver.add_argument("--receipt", type=Path, default=OWNER_RECEIPT_PATH)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "zero-call-preflight":
        result = zero_call_preflight(receipt_path=args.receipt)
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    if args.command == "execute-live":
        result = execute_live_generation(
            receipt_path=args.receipt,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            target_pairs=args.target_pairs,
        )
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0 if result.get("result") == "DONE" else 2
    if args.command == "verify":
        result = verify_published_bundle(
            args.data_dir, args.evidence_dir, receipt_path=args.receipt
        )
        print(json.dumps(result, indent=2, sort_keys=True, ensure_ascii=False))
        return 0
    raise P4T2AGenerationError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(cli())
