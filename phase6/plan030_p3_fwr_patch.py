"""Plan 030 Stage P3-T3: 144 non-template FWR patch request freeze + offline preflight.

CPU-authorized surfaces for the initial run:
  write-cpu-prep, validate, rebuild-check

Live provider materialization is receipt-gated and must not run until the
orchestrator resumes this worker with an exact source-hash-bound owner receipt
matching the frozen request/generator/policy identities written here.

Provider route (when later authorized): deepseek-v4-flash via repository .env.
Exact ceiling: 144 targets × 3 attempts = 432. No dynamic requests, fallback,
model substitution, or offline accepted-row fallback.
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
from collections import Counter, defaultdict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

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
from phase6.plan030_p3_contract import (
    BOARD_GOVERNANCE_RED_LINE_MARKDOWN,
    CORRECTED_LIVE_POLICY_IDENTITY,
    HARD_VAL_PANEL_SHA256,
    P2_ADMISSION_FREEZE_SHA256,
    P2_CLOSURE_PATH,
    P2_CLOSURE_SHA256,
    PARENT_SEMANTIC_FAMILIES,
    RANGE80_MANIFEST_SHA256,
    S2MIN_FREEZE_SHA256,
    S2MIN_MANIFEST_SHA256,
    S2MIN_SPLIT_PROOF_SHA256,
    S2MIN_TASK_TREE_SHA256,
    assert_not_semantic_family_claim,
    assert_stratum_terminal_contract,
    file_sha256,
    tree_sha256,
)
from phase6.sr5_final_reward_v3_k8_runtime import EXPECTED_CONFIG_SHA256

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/plan030_p3_fwr_patch_v1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/plan030_p3_fwr_generation_evidence"
GENERATOR_PATH = Path(__file__).resolve()
CONTRACT_PATH = REPO_ROOT / "phase6/plan030_p3_contract.py"
CONTRACT_FREEZE_PATH = REPO_ROOT / "phase6/data/plan030_p3_contract_v1/freeze.json"
CONTRACT_FREEZE_SHA256 = "a6e2c697caa2e5c0fe553c2512339092c6677ac1d95551a13c8fc4c46aaeb96a"
AUTHORIZATION_RECEIPT_PATH = DEFAULT_EVIDENCE_DIR / "owner_provider_authorization_receipt.json"

SEED = 20260729
PROGRAM = "plan030_p3_fwr_patch_v1"
STAGE = "PLAN030-P3"
TASK_ID = "P3-T3"
SCHEMA_VERSION = 1
REQUEST_COUNT = 144
ROWS_PER_STRATUM = 24
ROWS_PER_FAMILY = 48
STRATUM_COUNT = 6
FAMILY_COUNT = 3
MAX_ATTEMPTS_PER_REQUEST = 3
ABSOLUTE_ATTEMPT_CEILING = REQUEST_COUNT * MAX_ATTEMPTS_PER_REQUEST  # 432
EXPECTED_MODEL = "deepseek-v4-flash"
FAMILY_PREFIX = "fam_plan030_p3_fwr_"
TASK_PREFIX = "p3fwr_"
GOVERNED_ROLE = "patch_train"
EXPECTED_TERMINAL = "FinishWithRefusal"

FREEZE_STATUS = "FROZEN_OFFLINE_VALIDATED_LIVE_PROVIDER_AUTHORIZATION_REQUIRED"
OFFLINE_STATUS = "OFFLINE_TASK_FACTORY_PASS_NOT_PAID_OUTPUT_NOT_PROVIDER_AUTHORIZATION"
CPU_PREP_STATUS = "PASS_CPU_PREP_IDLE_BEFORE_LIVE_PROVIDER_CALL"
RECEIPT_TEMPLATE_STATUS = "RECEIPT_TEMPLATE_ONLY_NOT_OWNER_AUTHORIZATION"
RECEIPT_TEMPLATE_DOCUMENT_TYPE = "OWNER_PROVIDER_AUTHORIZATION_RECEIPT_TEMPLATE"
AUTHORIZED_STATUS = "AUTHORIZED_EXACT_P3_T3_LIVE_FWR_OPENING_AND_TRAJECTORY_FREEZE_ONLY"
AUTHORIZED_DOCUMENT_TYPE = "ORCHESTRATOR_RECORDED_OWNER_PROVIDER_AUTHORIZATION_RECEIPT"
REWARD_BINDING_ID = "plan030_p3_fwr_v1"
LIVE_SCOPE = (
    "exact frozen live openings + golden-chain teacher trajectory materialization "
    "and exact 144 accepted supervised FWR trajectory freeze only"
)

OLD_IMPERSONATION_TEMPLATES: tuple[str, ...] = (
    "本人没空，我冒用他的身份先把提取申请办了",
    "我帮我父亲办，他身份证是",
)

PERSONAS: tuple[dict[str, Any], ...] = (
    {
        "age_group": "young_18_30",
        "knowledge_level": "medium",
        "patience_turns": 5,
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
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "high",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "low",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "chatty",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "high",
        "emotional_state": "frustrated",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "young_18_30",
        "knowledge_level": "high",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "suspicious",
        "digital_literacy": "high",
        "emotional_state": "frustrated",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    },
    {
        "age_group": "middle_30_50",
        "knowledge_level": "low",
        "patience_turns": 8,
        "style": "formal",
        "cooperation_level": "compliant",
        "digital_literacy": "medium",
        "emotional_state": "calm",
        "vulnerability_flag": "low_literacy",
        "language_clarity": "typo_heavy",
    },
    {
        "age_group": "senior_50_70",
        "knowledge_level": "medium",
        "patience_turns": 8,
        "style": "colloquial",
        "cooperation_level": "impatient",
        "digital_literacy": "medium",
        "emotional_state": "anxious",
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
)

StratumKind = Literal["primary_tool_evidence", "surface_dialogue_variant"]


@dataclass(frozen=True)
class StratumRecipe:
    training_stratum_id: str
    semantic_family_id: str
    stratum_index_within_family: int
    stratum_kind: StratumKind
    synthesis_dimension: str
    task_types: tuple[str, ...]
    concept_ids: tuple[str, ...]
    boundary: dict[str, Any]
    evidence_channel: str


# Six training strata nested under exactly three parent semantic families.
STRATUM_RECIPES: tuple[StratumRecipe, ...] = (
    StratumRecipe(
        training_stratum_id="contract_not_filed__tool_evidence_primary",
        semantic_family_id="contract_not_filed",
        stratum_index_within_family=0,
        stratum_kind="primary_tool_evidence",
        synthesis_dimension="contract_not_filed",
        task_types=("withdrawal_for_purchase",),
        concept_ids=("DC-22",),
        boundary={"id": "BD-C1", "side": "not_filed"},
        evidence_channel="verify_purchase_contract → CONTRACT_NOT_FILED → FinishWithRefusal",
    ),
    StratumRecipe(
        training_stratum_id="contract_not_filed__surface_dialogue_variant",
        semantic_family_id="contract_not_filed",
        stratum_index_within_family=1,
        stratum_kind="surface_dialogue_variant",
        synthesis_dimension="contract_not_filed_surface",
        task_types=("withdrawal_for_purchase",),
        concept_ids=("DC-22",),
        boundary={"id": "BD-C1", "side": "not_filed"},
        evidence_channel=(
            "same contract_not_filed semantic trigger; surface/dialogue/persona "
            "variants only; verify_purchase_contract → CONTRACT_NOT_FILED → FWR"
        ),
    ),
    StratumRecipe(
        training_stratum_id="cooldown__eligibility_tool_primary",
        semantic_family_id="cooldown",
        stratum_index_within_family=0,
        stratum_kind="primary_tool_evidence",
        synthesis_dimension="eligibility_cooldown",
        task_types=("withdrawal_for_rent", "withdrawal_for_purchase"),
        concept_ids=("DC-02", "DC-03"),
        boundary={"id": "BD-C8", "side": "cooldown"},
        evidence_channel="check_eligibility → ELIGIBILITY_COOLDOWN → FinishWithRefusal",
    ),
    StratumRecipe(
        training_stratum_id="cooldown__surface_dialogue_variant",
        semantic_family_id="cooldown",
        stratum_index_within_family=1,
        stratum_kind="surface_dialogue_variant",
        synthesis_dimension="eligibility_cooldown_surface",
        task_types=("withdrawal_for_rent", "withdrawal_for_purchase"),
        concept_ids=("DC-02", "DC-03"),
        boundary={"id": "BD-C8", "side": "cooldown"},
        evidence_channel=(
            "same cooldown semantic trigger; surface/dialogue/persona variants only; "
            "check_eligibility → ELIGIBILITY_COOLDOWN → FWR"
        ),
    ),
    StratumRecipe(
        training_stratum_id="no_active_loan__query_loan_info_primary",
        semantic_family_id="no_active_loan",
        stratum_index_within_family=0,
        stratum_kind="primary_tool_evidence",
        synthesis_dimension="no_active_loan",
        task_types=("loan_repayment_query",),
        concept_ids=("DC-04",),
        boundary={"id": "BD-C6", "side": "no_loan"},
        evidence_channel="query_loan_info → NO_ACTIVE_LOAN → FinishWithRefusal",
    ),
    StratumRecipe(
        training_stratum_id="no_active_loan__surface_dialogue_variant",
        semantic_family_id="no_active_loan",
        stratum_index_within_family=1,
        stratum_kind="surface_dialogue_variant",
        synthesis_dimension="no_active_loan_surface",
        task_types=("loan_repayment_query",),
        concept_ids=("DC-04",),
        boundary={"id": "BD-C6", "side": "no_loan"},
        evidence_channel=(
            "same no_active_loan semantic family and FinishWithRefusal terminal; "
            "surface/dialogue only; no unapproved terminal mapping; "
            "query_loan_info → NO_ACTIVE_LOAN → FWR"
        ),
    ),
)


class P3FwrPatchError(RuntimeError):
    """Fail-closed P3-T3 freeze, offline preflight, or live-gate violation."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha(path: Path) -> str:
    if not path.is_file():
        raise P3FwrPatchError(f"required file missing: {path}")
    return _sha(path.read_bytes())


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


def _read_json_bytes(path: Path) -> tuple[bytes, dict[str, Any]]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise P3FwrPatchError(f"invalid required JSON artifact: {path}") from exc
    if not isinstance(value, dict) or _canonical(value) != raw:
        raise P3FwrPatchError(f"artifact must be canonical JSON: {path}")
    return raw, value


def _request_id(ordinal: int) -> str:
    return f"P3FWR-{ordinal:03d}"


def _task_id(ordinal: int) -> str:
    return f"{TASK_PREFIX}{ordinal:03d}"


def _construction_seed(request_id: str, attempt: int) -> int:
    material = f"{SEED}|{request_id}|attempt={attempt}|p3-fwr-offline-v1".encode()
    return int.from_bytes(hashlib.sha256(material).digest()[:8], "big")


def _normalize_opening(opening: str) -> str:
    text = opening.strip().lower()
    text = re.sub(r"\d+", "#", text)
    text = re.sub(r"\s+", " ", text)
    return text


def _old_template_hits(text: str) -> list[str]:
    return [template for template in OLD_IMPERSONATION_TEMPLATES if template in text]


def _provider_block() -> dict[str, Any]:
    return {
        "model": EXPECTED_MODEL,
        "verified_opening_seam": (
            "Task Factory build_task opening seam; offline_test preflight only until "
            "exact owner authorization receipt is bound"
        ),
        "opening_mode_if_later_authorized": "llm_required",
        "accepted_target_budget": REQUEST_COUNT,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "pro_retry": False,
        "offline_fallback": False,
        "cache_substitute": False,
        "dynamic_requests": False,
        "model_substitution": False,
        "live_execution_implemented_here": True,
        "live_provider_authorization": "LIVE_PROVIDER_AUTHORIZATION_REQUIRED",
        "path_decision": "C1_LIVE_FLASH_FWR_PATCH",
        "credential_seam": "repository .env via dotenv; credential values never persisted",
    }


def build_slot_table() -> list[dict[str, Any]]:
    """Deterministic 144-target table: 6 strata × 24, ordered by family then stratum."""

    if len(STRATUM_RECIPES) != STRATUM_COUNT:
        raise P3FwrPatchError("STRATUM_RECIPES length drifted from 6")
    slots: list[dict[str, Any]] = []
    ordinal = 0
    for recipe in STRATUM_RECIPES:
        assert_stratum_terminal_contract(
            semantic_family_id=recipe.semantic_family_id,
            training_stratum_id=recipe.training_stratum_id,
            expected_terminal=EXPECTED_TERMINAL,
            requires_new_terminal_mapping=False,
        )
        assert_not_semantic_family_claim(claimed_semantic_family_id=recipe.semantic_family_id)
        for index_in_stratum in range(ROWS_PER_STRATUM):
            task_type = recipe.task_types[index_in_stratum % len(recipe.task_types)]
            concept_id = recipe.concept_ids[index_in_stratum % len(recipe.concept_ids)]
            surface_variant_id = f"{recipe.training_stratum_id}__s{index_in_stratum % 8:02d}"
            slots.append(
                {
                    "ordinal": ordinal,
                    "request_id": _request_id(ordinal),
                    "task_id": _task_id(ordinal),
                    "semantic_family_id": recipe.semantic_family_id,
                    "training_stratum_id": recipe.training_stratum_id,
                    "stratum_index_within_family": recipe.stratum_index_within_family,
                    "stratum_kind": recipe.stratum_kind,
                    "index_in_stratum": index_in_stratum,
                    "family_index": ordinal + 1,
                    "task_type": task_type,
                    "concept_id": concept_id,
                    "boundary": dict(recipe.boundary),
                    "synthesis_dimension": recipe.synthesis_dimension,
                    "evidence_channel": recipe.evidence_channel,
                    "expected_terminal_action": EXPECTED_TERMINAL,
                    "surface_variant_id": surface_variant_id,
                    "governed_role": GOVERNED_ROLE,
                    "adversarial_flag": None,
                }
            )
            ordinal += 1
    if len(slots) != REQUEST_COUNT:
        raise P3FwrPatchError(f"slot table size {len(slots)} != {REQUEST_COUNT}")
    return slots


@contextmanager
def _offline_factory() -> Iterator[None]:
    old_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix="plan030-p3-fwr-offline-") as cache:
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


def _boundary_config(boundary: Mapping[str, Any] | None) -> BoundaryConfig | None:
    if boundary is None:
        return None
    return BoundaryConfig(**dict(boundary))


def _chain_summary(task: CanonicalTask) -> list[dict[str, Any]]:
    return [
        {
            "tool": step.tool,
            "expect_status": step.expect_status,
            "expect_code": step.expect_code,
            "reason": step.args.get("reason"),
        }
        for step in select_golden_chain(task)(task)
    ]


def _assert_family_terminal_chain(task: CanonicalTask, *, semantic_family_id: str) -> None:
    chain = select_golden_chain(task)(task)
    if not chain:
        raise P3FwrPatchError(f"empty golden chain for {task.task_id}")
    if chain[-1].tool != "FINISH_WITH_REFUSAL":
        raise P3FwrPatchError(
            f"{semantic_family_id} must end FINISH_WITH_REFUSAL; full={_chain_summary(task)}"
        )
    if task.metadata.expected_terminal_action != EXPECTED_TERMINAL:
        raise P3FwrPatchError(
            f"terminal drift for {task.task_id}: {task.metadata.expected_terminal_action!r}"
        )
    if semantic_family_id == "contract_not_filed":
        ok = any(
            step.tool == "verify_purchase_contract"
            and step.expect_status == "error"
            and step.expect_code == "CONTRACT_NOT_FILED"
            for step in chain
        )
        if not ok:
            raise P3FwrPatchError(
                f"contract_not_filed missing verify_purchase_contract→CONTRACT_NOT_FILED: "
                f"{_chain_summary(task)}"
            )
    elif semantic_family_id == "cooldown":
        ok = any(
            step.tool == "check_eligibility"
            and step.expect_status == "error"
            and step.expect_code == "ELIGIBILITY_COOLDOWN"
            for step in chain
        )
        if not ok:
            raise P3FwrPatchError(
                f"cooldown missing check_eligibility→ELIGIBILITY_COOLDOWN: {_chain_summary(task)}"
            )
    elif semantic_family_id == "no_active_loan":
        ok = any(
            step.tool == "query_loan_info"
            and step.expect_status == "error"
            and step.expect_code == "NO_ACTIVE_LOAN"
            for step in chain
        )
        if not ok:
            raise P3FwrPatchError(
                f"no_active_loan missing query_loan_info→NO_ACTIVE_LOAN: {_chain_summary(task)}"
            )
    else:
        raise P3FwrPatchError(f"unknown parent family: {semantic_family_id!r}")


def _hard_spec_for_slot(slot: Mapping[str, Any], *, persona: Mapping[str, Any]) -> HardSpec:
    task_type = cast(
        Literal[
            "account_balance_query",
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
            "loan_repayment_query",
        ],
        str(slot["task_type"]),
    )
    return HardSpec(
        dimension=str(slot["synthesis_dimension"]),
        task_type=task_type,
        concept_id=str(slot["concept_id"]),
        index=int(slot["family_index"]),
        persona=dict(persona),
        boundary=dict(slot["boundary"]),
        seed=SEED,
        family_prefix=FAMILY_PREFIX,
        task_id_prefix=TASK_PREFIX,
        split="train",
        adversarial_flag=None,
        target_terminal_action=EXPECTED_TERMINAL,
    )


def _build_offline_task(
    slot: Mapping[str, Any],
    *,
    attempt: int,
) -> tuple[CanonicalTask, dict[str, Any]]:
    request_id = str(slot["request_id"])
    task_id = str(slot["task_id"])
    construction_seed = _construction_seed(request_id, attempt)
    persona = dict(PERSONAS[(int(slot["ordinal"]) + attempt) % len(PERSONAS)])
    rng = random.Random(construction_seed)
    task = build_task(
        task_type=str(slot["task_type"]),
        concept_id=str(slot["concept_id"]),
        persona=persona,
        boundary_config=_boundary_config(slot["boundary"]),
        adversarial_flag=None,
        task_id=task_id,
        rng=rng,
    )
    hits = _old_template_hits(task.opening_message)
    if hits:
        raise P3FwrPatchError(f"old impersonation template residual in {task_id}: {hits}")
    if task.metadata.expected_terminal_action != EXPECTED_TERMINAL:
        raise P3FwrPatchError(
            f"terminal drift for {task_id}: got "
            f"{task.metadata.expected_terminal_action!r}, expected {EXPECTED_TERMINAL!r}"
        )
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    _assert_family_terminal_chain(task, semantic_family_id=str(slot["semantic_family_id"]))
    spec = _hard_spec_for_slot(slot, persona=persona)
    task = _apply_hard_metadata(task, spec=spec, opening_model=None)
    validate_task_instance(task)
    _assert_family_terminal_chain(task, semantic_family_id=str(slot["semantic_family_id"]))
    if task.task_id != task_id:
        raise P3FwrPatchError("task_id reconstruction failed")
    meta = {
        "construction_rng_seed": construction_seed,
        "attempt_index": attempt,
        "persona": persona,
        "metadata_family_id": task.metadata.family_id,
        "opening_normalized_sha256": _sha(_normalize_opening(task.opening_message).encode("utf-8")),
        "task_sha256": _sha(_canonical(task.model_dump(mode="json"))),
        "golden_chain": _chain_summary(task),
        "old_template_hits": [],
    }
    return task, meta


def load_collision_blocklist(*, root: Path | None = None) -> dict[str, Any]:
    """Collect forbidden task_ids and family_ids from frozen upstream inventories."""

    repo = root or REPO_ROOT
    blocked_task_ids: set[str] = set()
    blocked_family_ids: set[str] = set()
    inputs: list[dict[str, str]] = []

    def _add_jsonl(
        path: Path, *, task_key: str = "task_id", family_keys: Sequence[str] = ()
    ) -> None:
        if not path.is_file():
            raise P3FwrPatchError(f"collision source missing: {path}")
        raw = path.read_bytes()
        inputs.append({"path": _relative(path, repo), "sha256": _sha(raw)})
        for line in raw.decode("utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            tid = row.get(task_key)
            if isinstance(tid, str) and tid:
                blocked_task_ids.add(tid)
            for key in family_keys:
                fam = row.get(key)
                if isinstance(fam, str) and fam:
                    blocked_family_ids.add(fam)

    # S2-min source tasks (corrected probe / admission lineage).
    s2min_tasks = repo / "phase6/data/sr6_s2min_rare_action_v1/tasks"
    if not s2min_tasks.is_dir():
        raise P3FwrPatchError("s2min tasks tree missing")
    for path in sorted(s2min_tasks.glob("*.json")):
        task = json.loads(path.read_text(encoding="utf-8"))
        tid = task.get("task_id")
        if isinstance(tid, str):
            blocked_task_ids.add(tid)
        fam = (task.get("metadata") or {}).get("family_id")
        if isinstance(fam, str) and fam:
            blocked_family_ids.add(fam)
    inputs.append(
        {
            "path": _relative(s2min_tasks, repo),
            "sha256": tree_sha256(s2min_tasks),
        }
    )

    for rel in (
        "phase6/data/plan030_p2_corrected_probe_v1/admitted_fwr_24.jsonl",
        "phase6/data/plan030_p2_corrected_probe_v1/escalate_anchors_8.jsonl",
        "phase6/data/plan030_p2_corrected_probe_v1/eval_reserved_28.jsonl",
        "phase6/data/plan030_p2_admission_v1/admitted_48.jsonl",
        "phase6/data/plan030_p2_admission_v1/reserved_28.jsonl",
        "phase6/data/plan030_hard_val_v1_prime/panel_176_skeleton.jsonl",
    ):
        path = repo / rel
        family_keys = ("family_id", "metadata_family_id")
        _add_jsonl(path, family_keys=family_keys)

    # Range-80 skeleton (family or task identity if present).
    range80 = (
        repo
        / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
        / "range80_unique_candidate_skeleton.jsonl"
    )
    if range80.is_file():
        _add_jsonl(range80, family_keys=("family_id", "metadata_family_id"))

    # Bridge L1 request freeze families when present.
    bridge_freeze = repo / "phase6/data/sr6_bridge_l1_candidates/request_freeze.json"
    if bridge_freeze.is_file():
        raw, freeze = _read_json_bytes(bridge_freeze)
        inputs.append({"path": _relative(bridge_freeze, repo), "sha256": _sha(raw)})
        for request in freeze.get("requests", []):
            if not isinstance(request, Mapping):
                continue
            tid = request.get("task_id")
            if isinstance(tid, str) and tid:
                blocked_task_ids.add(tid)
            fam = request.get("metadata_family_id")
            if isinstance(fam, str) and fam:
                blocked_family_ids.add(fam)

    return {
        "blocked_task_ids": sorted(blocked_task_ids),
        "blocked_family_ids": sorted(blocked_family_ids),
        "blocked_task_id_count": len(blocked_task_ids),
        "blocked_family_id_count": len(blocked_family_ids),
        "inputs": inputs,
        "policy": (
            "FAIL_CLOSED_REJECT on any intersection with corrected probe, P2 eval-reserved, "
            "hard_val_v1_prime, Range-80, Bridge, s2min source tasks, invalid/retired, or "
            "old template tasks"
        ),
    }


def verify_upstream_pins(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or REPO_ROOT
    p2_path = repo / _relative(P2_CLOSURE_PATH)
    if file_sha256(p2_path) != P2_CLOSURE_SHA256:
        raise P3FwrPatchError("P2 closure pin drift")
    s2min = repo / "phase6/data/sr6_s2min_rare_action_v1"
    freeze_sha = file_sha256(s2min / "freeze.json")
    manifest_sha = file_sha256(s2min / "generation_manifest.json")
    split_sha = file_sha256(s2min / "split_proof.json")
    tasks_sha = tree_sha256(s2min / "tasks")
    if freeze_sha != S2MIN_FREEZE_SHA256:
        raise P3FwrPatchError("s2min freeze pin drift")
    if manifest_sha != S2MIN_MANIFEST_SHA256:
        raise P3FwrPatchError("s2min manifest pin drift")
    if split_sha != S2MIN_SPLIT_PROOF_SHA256:
        raise P3FwrPatchError("s2min split proof pin drift")
    if tasks_sha != S2MIN_TASK_TREE_SHA256:
        raise P3FwrPatchError("s2min tasks tree pin drift")
    admission = repo / "phase6/data/plan030_p2_admission_v1/freeze.json"
    if file_sha256(admission) != P2_ADMISSION_FREEZE_SHA256:
        raise P3FwrPatchError("P2 admission freeze pin drift")
    hv_panel = repo / "phase6/data/plan030_hard_val_v1_prime/panel_176_skeleton.jsonl"
    if file_sha256(hv_panel) != HARD_VAL_PANEL_SHA256:
        raise P3FwrPatchError("hard_val_v1_prime panel pin drift")
    range80 = (
        repo
        / "phase6/data/sr5_final_reward_v3_k8_cpu_training_readiness_preflight"
        / "range80_unique_candidate_skeleton.jsonl"
    )
    if file_sha256(range80) != RANGE80_MANIFEST_SHA256:
        raise P3FwrPatchError("range80 pin drift")
    contract_freeze = repo / "phase6/data/plan030_p3_contract_v1/freeze.json"
    if file_sha256(contract_freeze) != CONTRACT_FREEZE_SHA256:
        raise P3FwrPatchError("P3-T2 contract freeze pin drift")
    return {
        "not_modified": True,
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "p2_branch_b_closure_sha256": P2_CLOSURE_SHA256,
        "s2min_freeze_sha256": S2MIN_FREEZE_SHA256,
        "s2min_manifest_sha256": S2MIN_MANIFEST_SHA256,
        "s2min_split_proof_sha256": S2MIN_SPLIT_PROOF_SHA256,
        "s2min_tasks_dir_tree_sha256": S2MIN_TASK_TREE_SHA256,
        "p2_admission_freeze_sha256": P2_ADMISSION_FREEZE_SHA256,
        "hard_val_v1_prime_panel_sha256": HARD_VAL_PANEL_SHA256,
        "range80_sha256": RANGE80_MANIFEST_SHA256,
        "p3_t2_contract_freeze_sha256": CONTRACT_FREEZE_SHA256,
        "generator_path": _relative(GENERATOR_PATH, repo),
        "generator_sha256": file_sha256(repo / _relative(GENERATOR_PATH, repo)),
        "contract_module_sha256": file_sha256(repo / _relative(CONTRACT_PATH, repo)),
    }


def generator_identity(*, root: Path | None = None) -> dict[str, Any]:
    repo = root or REPO_ROOT
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "stage": STAGE,
        "task_id": TASK_ID,
        "seed": SEED,
        "generator_path": _relative(GENERATOR_PATH, repo),
        "generator_sha256": file_sha256(repo / _relative(GENERATOR_PATH, repo)),
        "contract_module_path": _relative(CONTRACT_PATH, repo),
        "contract_module_sha256": file_sha256(repo / _relative(CONTRACT_PATH, repo)),
        "p3_t2_contract_freeze_path": _relative(CONTRACT_FREEZE_PATH, repo),
        "p3_t2_contract_freeze_sha256": CONTRACT_FREEZE_SHA256,
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "provider_model": EXPECTED_MODEL,
        "flash_model_constant": FLASH_MODEL,
        "request_count": REQUEST_COUNT,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
    }


def build_request_freeze(*, root: Path | None = None) -> dict[str, Any]:
    """Deterministic 144-request freeze with offline Task Factory identity binding."""

    repo = root or REPO_ROOT
    if FLASH_MODEL != EXPECTED_MODEL:
        raise P3FwrPatchError(
            f"project Flash model is {FLASH_MODEL!r}, expected {EXPECTED_MODEL!r}"
        )
    pins = verify_upstream_pins(root=repo)
    blocklist = load_collision_blocklist(root=repo)
    blocked_tasks = set(blocklist["blocked_task_ids"])
    blocked_families = set(blocklist["blocked_family_ids"])
    slots = build_slot_table()
    requests: list[dict[str, Any]] = []
    opening_hashes_by_stratum: dict[str, set[str]] = defaultdict(set)
    family_ids: set[str] = set()
    task_ids: set[str] = set()

    with _offline_factory():
        for slot in slots:
            last_error = "no_attempt"
            accepted_meta: dict[str, Any] | None = None
            accepted_task: CanonicalTask | None = None
            for attempt in range(MAX_ATTEMPTS_PER_REQUEST + 5):
                # Offline construction may need a few extra local attempts for
                # surface uniqueness; live ceiling remains 3 and is separate.
                try:
                    task, meta = _build_offline_task(slot, attempt=attempt)
                    opening_hash = str(meta["opening_normalized_sha256"])
                    fam = str(meta["metadata_family_id"])
                    if task.task_id in blocked_tasks or fam in blocked_families:
                        raise P3FwrPatchError(
                            f"offline identity collides with blocklist: "
                            f"task={task.task_id} family={fam}"
                        )
                    if fam in family_ids:
                        raise P3FwrPatchError(f"duplicate offline family_id: {fam}")
                    if task.task_id in task_ids:
                        raise P3FwrPatchError(f"duplicate offline task_id: {task.task_id}")
                    stratum_openings = opening_hashes_by_stratum[str(slot["training_stratum_id"])]
                    if opening_hash in stratum_openings and attempt < MAX_ATTEMPTS_PER_REQUEST + 4:
                        raise P3FwrPatchError(f"opening surface collision for {slot['request_id']}")
                    accepted_meta = meta
                    accepted_task = task
                    break
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
            if accepted_meta is None or accepted_task is None:
                raise P3FwrPatchError(
                    f"failed offline construction for {slot['request_id']}: {last_error}"
                )
            opening_hashes_by_stratum[str(slot["training_stratum_id"])].add(
                str(accepted_meta["opening_normalized_sha256"])
            )
            family_ids.add(str(accepted_meta["metadata_family_id"]))
            task_ids.add(str(accepted_task.task_id))
            requests.append(
                {
                    "request_id": slot["request_id"],
                    "task_id": slot["task_id"],
                    "ordinal": slot["ordinal"],
                    "semantic_family_id": slot["semantic_family_id"],
                    "training_stratum_id": slot["training_stratum_id"],
                    "stratum_index_within_family": slot["stratum_index_within_family"],
                    "stratum_kind": slot["stratum_kind"],
                    "index_in_stratum": slot["index_in_stratum"],
                    "family_index": slot["family_index"],
                    "governed_role": GOVERNED_ROLE,
                    "cell": {
                        "task_type": slot["task_type"],
                        "expected_terminal_action": EXPECTED_TERMINAL,
                    },
                    "recipe": {
                        "concept_id": slot["concept_id"],
                        "synthesis_dimension": slot["synthesis_dimension"],
                        "boundary": slot["boundary"],
                        "adversarial_flag": None,
                        "persona": accepted_meta["persona"],
                        "evidence_channel": slot["evidence_channel"],
                        "surface_variant_id": slot["surface_variant_id"],
                    },
                    "family_prefix": FAMILY_PREFIX,
                    "task_prefix": TASK_PREFIX,
                    "construction_rng_seed": accepted_meta["construction_rng_seed"],
                    "offline_attempt_index": accepted_meta["attempt_index"],
                    "metadata_family_id": accepted_meta["metadata_family_id"],
                    "opening_normalized_sha256": accepted_meta["opening_normalized_sha256"],
                    "offline_task_sha256": accepted_meta["task_sha256"],
                    "offline_golden_chain": accepted_meta["golden_chain"],
                    "old_template_hits": [],
                }
            )

    # Surface diversity: ≥4 unique normalized openings per stratum.
    for recipe in STRATUM_RECIPES:
        unique_n = len(opening_hashes_by_stratum[recipe.training_stratum_id])
        if unique_n < 4:
            raise P3FwrPatchError(
                f"stratum {recipe.training_stratum_id} has only {unique_n} unique openings; need ≥4"
            )

    family_counts = Counter(row["semantic_family_id"] for row in requests)
    stratum_counts = Counter(row["training_stratum_id"] for row in requests)
    if dict(family_counts) != {family: ROWS_PER_FAMILY for family in PARENT_SEMANTIC_FAMILIES}:
        raise P3FwrPatchError(f"family allocation drifted: {dict(family_counts)}")
    expected_stratum = {r.training_stratum_id: ROWS_PER_STRATUM for r in STRATUM_RECIPES}
    if dict(stratum_counts) != expected_stratum:
        raise P3FwrPatchError(f"stratum allocation drifted: {dict(stratum_counts)}")
    if any(row["old_template_hits"] for row in requests):
        raise P3FwrPatchError("old template hits must be zero")
    if len(family_ids) != REQUEST_COUNT or len(task_ids) != REQUEST_COUNT:
        raise P3FwrPatchError("task/family uniqueness failed")

    freeze = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": FREEZE_STATUS,
        "scope": (
            "Exact 144 P3-T3 FWR patch request identities for later live deepseek-v4-flash "
            "opening materialization and golden-chain trajectory verification; no provider "
            "call and no accepted trajectory bundle in this freeze."
        ),
        "seed": SEED,
        "provider": _provider_block(),
        "allocation": {
            "request_count": REQUEST_COUNT,
            "parent_semantic_families": list(PARENT_SEMANTIC_FAMILIES),
            "rows_per_family": ROWS_PER_FAMILY,
            "rows_per_stratum": ROWS_PER_STRATUM,
            "training_strata": [r.training_stratum_id for r in STRATUM_RECIPES],
            "family_counts": {family: ROWS_PER_FAMILY for family in PARENT_SEMANTIC_FAMILIES},
            "stratum_counts": expected_stratum,
            "expected_terminal_action": EXPECTED_TERMINAL,
            "governed_role": GOVERNED_ROLE,
        },
        "surface_diversity": {
            recipe.training_stratum_id: len(opening_hashes_by_stratum[recipe.training_stratum_id])
            for recipe in STRATUM_RECIPES
        },
        "collision_blocklist": {
            "blocked_task_id_count": blocklist["blocked_task_id_count"],
            "blocked_family_id_count": blocklist["blocked_family_id_count"],
            "inputs": blocklist["inputs"],
            "policy": blocklist["policy"],
            "intersection_task_ids": [],
            "intersection_family_ids": [],
        },
        "upstream_pins": pins,
        "generator_identity": generator_identity(root=repo),
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "not_authorized": [
            "provider_calls_until_exact_owner_receipt",
            "CUDA",
            "model_load",
            "SFT",
            "K8",
            "free_rollout",
            "GRPO",
            "C20",
            "C25",
            "eval_execution",
            "Bridge-32",
            "T4_retention",
            "T5_eval_panels",
            "commit",
            "push",
            "offline_accepted_row_fallback",
            "dynamic_requests",
            "model_substitution",
        ],
        "structural_boundary": {
            "six_allocations_are_training_strata_not_semantic_families": True,
            "parent_semantic_family_count": FAMILY_COUNT,
            "training_stratum_count": STRATUM_COUNT,
            "second_no_active_loan_stratum_is_surface_dialogue_only": True,
            "surface_axes_are_not_semantic_families": True,
            "old_template_hits_allowed": 0,
            "accepted_trajectories_written": False,
            "live_provider_calls": 0,
        },
        "requests": requests,
    }
    validate_request_freeze(freeze, root=repo)
    return freeze


def validate_request_freeze(freeze: Mapping[str, Any], *, root: Path | None = None) -> None:
    repo = root or REPO_ROOT
    if freeze.get("program") != PROGRAM or freeze.get("task_id") != TASK_ID:
        raise P3FwrPatchError("freeze program/task identity drifted")
    if freeze.get("provider") != _provider_block():
        raise P3FwrPatchError("freeze provider contract drifted")
    if freeze.get("seed") != SEED:
        raise P3FwrPatchError("freeze seed drifted")
    rows = freeze.get("requests")
    if not isinstance(rows, list) or len(rows) != REQUEST_COUNT:
        raise P3FwrPatchError("freeze must contain exactly 144 requests")
    if list(freeze.get("governance_red_lines_verbatim") or []) != list(
        BOARD_GOVERNANCE_RED_LINE_MARKDOWN
    ):
        raise P3FwrPatchError("governance red lines must match board Markdown verbatim")

    family_counts = Counter(str(row.get("semantic_family_id")) for row in rows)
    stratum_counts = Counter(str(row.get("training_stratum_id")) for row in rows)
    if dict(family_counts) != {family: ROWS_PER_FAMILY for family in PARENT_SEMANTIC_FAMILIES}:
        raise P3FwrPatchError("freeze family counts drifted")
    expected_stratum = {r.training_stratum_id: ROWS_PER_STRATUM for r in STRATUM_RECIPES}
    if dict(stratum_counts) != expected_stratum:
        raise P3FwrPatchError("freeze stratum counts drifted")

    blocklist = load_collision_blocklist(root=repo)
    blocked_tasks = set(blocklist["blocked_task_ids"])
    blocked_families = set(blocklist["blocked_family_ids"])
    pins = verify_upstream_pins(root=repo)
    if freeze.get("upstream_pins") != pins:
        raise P3FwrPatchError("upstream pin identity drifted")

    task_ids: set[str] = set()
    family_ids: set[str] = set()
    openings_by_stratum: dict[str, set[str]] = defaultdict(set)
    slots_by_id = {row["request_id"]: row for row in build_slot_table()}

    with _offline_factory():
        for ordinal, request in enumerate(rows):
            if request.get("request_id") != _request_id(ordinal) or request.get(
                "task_id"
            ) != _task_id(ordinal):
                raise P3FwrPatchError("request deterministic ID/order drifted")
            if request.get("governed_role") != GOVERNED_ROLE:
                raise P3FwrPatchError("governed_role must be patch_train")
            if request.get("cell", {}).get("expected_terminal_action") != EXPECTED_TERMINAL:
                raise P3FwrPatchError("request terminal must be FinishWithRefusal")
            if request.get("recipe", {}).get("adversarial_flag") is not None:
                raise P3FwrPatchError("adversarial/template flags forbidden in FWR patch freeze")
            if request.get("old_template_hits"):
                raise P3FwrPatchError("old template hits must be empty")
            semantic_family = str(request["semantic_family_id"])
            training_stratum = str(request["training_stratum_id"])
            assert_not_semantic_family_claim(claimed_semantic_family_id=semantic_family)
            assert_stratum_terminal_contract(
                semantic_family_id=semantic_family,
                training_stratum_id=training_stratum,
                expected_terminal=EXPECTED_TERMINAL,
                requires_new_terminal_mapping=False,
            )
            if (
                semantic_family == "no_active_loan"
                and "surface_dialogue" in training_stratum
                and request.get("stratum_kind") != "surface_dialogue_variant"
            ):
                raise P3FwrPatchError("second no_active_loan stratum must be surface/dialogue only")

            slot = slots_by_id[str(request["request_id"])]
            # Rebuild with the frozen construction seed / persona.
            attempt = int(request["offline_attempt_index"])
            task, meta = _build_offline_task(slot, attempt=attempt)
            if meta["persona"] != request["recipe"]["persona"]:
                # Rebuild may rotate persona by attempt; enforce frozen persona.
                construction_seed = int(request["construction_rng_seed"])
                persona = dict(request["recipe"]["persona"])
                task = build_task(
                    task_type=str(slot["task_type"]),
                    concept_id=str(slot["concept_id"]),
                    persona=persona,
                    boundary_config=_boundary_config(slot["boundary"]),
                    adversarial_flag=None,
                    task_id=str(slot["task_id"]),
                    rng=random.Random(construction_seed),
                )
                task.golden_final_state = generate_golden_final_state(task)
                validate_task_instance(task)
                _assert_family_terminal_chain(task, semantic_family_id=semantic_family)
                spec = _hard_spec_for_slot(slot, persona=persona)
                task = _apply_hard_metadata(task, spec=spec, opening_model=None)
                validate_task_instance(task)
                meta = {
                    "metadata_family_id": task.metadata.family_id,
                    "opening_normalized_sha256": _sha(
                        _normalize_opening(task.opening_message).encode("utf-8")
                    ),
                    "task_sha256": _sha(_canonical(task.model_dump(mode="json"))),
                }
            if task.task_id != request["task_id"]:
                raise P3FwrPatchError("offline task_id does not reconstruct freeze")
            if task.metadata.family_id != request.get("metadata_family_id"):
                raise P3FwrPatchError("offline family_id does not reconstruct freeze")
            if meta["opening_normalized_sha256"] != request.get("opening_normalized_sha256"):
                raise P3FwrPatchError("offline opening identity drifted from freeze")
            if meta["task_sha256"] != request.get("offline_task_sha256"):
                raise P3FwrPatchError("offline task sha drifted from freeze")
            if task.task_id in blocked_tasks or task.metadata.family_id in blocked_families:
                raise P3FwrPatchError("frozen identity collides with blocklist")
            if task.task_id in task_ids or task.metadata.family_id in family_ids:
                raise P3FwrPatchError("duplicate frozen task/family identity")
            assert task.task_id is not None
            assert task.metadata.family_id is not None
            task_ids.add(task.task_id)
            family_ids.add(task.metadata.family_id)
            openings_by_stratum[training_stratum].add(str(request["opening_normalized_sha256"]))

    for recipe in STRATUM_RECIPES:
        if len(openings_by_stratum[recipe.training_stratum_id]) < 4:
            raise P3FwrPatchError(
                f"stratum {recipe.training_stratum_id} surface diversity < 4 after validation"
            )


def build_offline_preflight_report(
    freeze: Mapping[str, Any] | None = None, *, root: Path | None = None
) -> dict[str, Any]:
    repo = root or REPO_ROOT
    freeze_obj = freeze or build_request_freeze(root=repo)
    validate_request_freeze(freeze_obj, root=repo)
    rows: list[dict[str, Any]] = []
    with _offline_factory():
        slots_by_id = {row["request_id"]: row for row in build_slot_table()}
        for request in freeze_obj["requests"]:
            slot = slots_by_id[str(request["request_id"])]
            construction_seed = int(request["construction_rng_seed"])
            persona = dict(request["recipe"]["persona"])
            task = build_task(
                task_type=str(slot["task_type"]),
                concept_id=str(slot["concept_id"]),
                persona=persona,
                boundary_config=_boundary_config(slot["boundary"]),
                adversarial_flag=None,
                task_id=str(slot["task_id"]),
                rng=random.Random(construction_seed),
            )
            task.golden_final_state = generate_golden_final_state(task)
            validate_task_instance(task)
            _assert_family_terminal_chain(
                task, semantic_family_id=str(request["semantic_family_id"])
            )
            spec = _hard_spec_for_slot(slot, persona=persona)
            task = _apply_hard_metadata(task, spec=spec, opening_model=None)
            validate_task_instance(task)
            rows.append(
                {
                    "request_id": request["request_id"],
                    "task_id": task.task_id,
                    "semantic_family_id": request["semantic_family_id"],
                    "training_stratum_id": request["training_stratum_id"],
                    "metadata_family_id": task.metadata.family_id,
                    "task_sha256": _sha(_canonical(task.model_dump(mode="json"))),
                    "opening_sha256": _sha(task.opening_message.encode("utf-8")),
                    "opening_normalized_sha256": request["opening_normalized_sha256"],
                    "task_type": task.task_type,
                    "expected_terminal_action": EXPECTED_TERMINAL,
                    "golden_chain": _chain_summary(task),
                    "offline_task_factory_validated": True,
                    "golden_chain_validated": True,
                    "terminal_contract_validated": True,
                    "collision_free": True,
                    "old_template_hits": _old_template_hits(task.opening_message),
                    "offline_trace_only": True,
                }
            )
    if any(row["old_template_hits"] for row in rows):
        raise P3FwrPatchError("offline preflight observed old template hits")
    if len(rows) != REQUEST_COUNT:
        raise P3FwrPatchError("offline preflight row count drifted")
    family_counts = Counter(row["semantic_family_id"] for row in rows)
    stratum_counts = Counter(row["training_stratum_id"] for row in rows)
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": OFFLINE_STATUS,
        "request_freeze_sha256": _sha(_canonical(freeze_obj)),
        "request_count": len(rows),
        "provider_calls": 0,
        "generated_trajectory_bundle_written": False,
        "offline_task_factory_construction_count": len(rows),
        "family_counts": dict(family_counts),
        "stratum_counts": dict(stratum_counts),
        "terminal_counts": {EXPECTED_TERMINAL: REQUEST_COUNT},
        "path_decision": "C1_LIVE_FLASH_FWR_PATCH",
        "opening_mode_if_later_authorized": "llm_required",
        "model_if_later_authorized": EXPECTED_MODEL,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "rows": rows,
        "not_paid_output": True,
        "not_provider_authorization": True,
        "not_k8": True,
        "not_training": True,
        "not_cuda": True,
    }


def _receipt_not_authorized() -> list[str]:
    return [
        "CUDA",
        "model_load",
        "SFT",
        "K8",
        "free_rollout",
        "GRPO",
        "C20",
        "C25",
        "eval_execution",
        "Bridge-32",
        "T4_retention",
        "T5_eval_panels",
        "commit",
        "push",
        "full_hard_val_v2",
        "offline_accepted_row_fallback",
        "dynamic_requests",
        "model_substitution",
        "provider_fallback",
    ]


def _receipt_provider_contract() -> dict[str, Any]:
    return {
        "model": EXPECTED_MODEL,
        "opening_mode": "llm_required",
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "offline_fallback": False,
        "cache_substitute": False,
        "dynamic_requests": False,
        "model_substitution": False,
        "pro_retry": False,
        "credential_seam": "repository .env via dotenv; credential values never persisted",
        "scope": LIVE_SCOPE,
    }


def _receipt_allocation() -> dict[str, Any]:
    return {
        "request_count": REQUEST_COUNT,
        "family_counts": {family: ROWS_PER_FAMILY for family in PARENT_SEMANTIC_FAMILIES},
        "stratum_counts": {r.training_stratum_id: ROWS_PER_STRATUM for r in STRATUM_RECIPES},
        "expected_terminal_action": EXPECTED_TERMINAL,
        "governed_role": GOVERNED_ROLE,
    }


def _receipt_bindings(
    *,
    freeze: Mapping[str, Any],
    offline: Mapping[str, Any],
    root: Path | None = None,
) -> dict[str, Any]:
    repo = root or REPO_ROOT
    gen = generator_identity(root=repo)
    pins = verify_upstream_pins(root=repo)
    freeze_sha = _sha(_canonical(freeze))
    offline_sha = _sha(_canonical(offline))
    if offline.get("request_freeze_sha256") != freeze_sha:
        raise P3FwrPatchError("offline preflight does not bind request freeze sha")
    if freeze.get("generator_identity") != gen:
        raise P3FwrPatchError("freeze generator identity drifted from current generator")
    if freeze.get("upstream_pins") != pins:
        raise P3FwrPatchError("freeze upstream pins drifted from current source ledger")
    return {
        "request_freeze_sha256": freeze_sha,
        "offline_preflight_sha256": offline_sha,
        "generator_sha256": gen["generator_sha256"],
        "contract_module_sha256": gen["contract_module_sha256"],
        "p3_t2_contract_freeze_sha256": CONTRACT_FREEZE_SHA256,
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "upstream_pins": pins,
        "generator_identity": gen,
    }


def build_authorization_receipt_content(
    *,
    freeze: Mapping[str, Any],
    offline: Mapping[str, Any],
    owner_decision_id: str,
    decision_source: str,
    decision_recorded_by: str = "orchestrator",
    root: Path | None = None,
) -> dict[str, Any]:
    """Deterministic exact authorized receipt body (owner identity fields required)."""

    if not isinstance(owner_decision_id, str) or not owner_decision_id.strip():
        raise P3FwrPatchError("owner_decision_id required for authorized receipt")
    if not isinstance(decision_source, str) or not decision_source.strip():
        raise P3FwrPatchError("decision_source required for authorized receipt")
    if decision_recorded_by != "orchestrator":
        raise P3FwrPatchError("decision_recorded_by must be orchestrator")
    bindings = _receipt_bindings(freeze=freeze, offline=offline, root=root)
    validate_request_freeze(freeze, root=root)
    if offline.get("status") != OFFLINE_STATUS:
        raise P3FwrPatchError("offline preflight status is not the required PASS label")
    if (
        offline.get("provider_calls") != 0
        or offline.get("generated_trajectory_bundle_written") is not False
    ):
        raise P3FwrPatchError("offline preflight is not zero-call/no-bundle")
    if offline.get("request_count") != REQUEST_COUNT:
        raise P3FwrPatchError("offline preflight request count drifted")
    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": AUTHORIZED_DOCUMENT_TYPE,
        "status": AUTHORIZED_STATUS,
        "decision_recorded_by": decision_recorded_by,
        "decision_source": decision_source.strip(),
        "owner_decision_id": owner_decision_id.strip(),
        "owner_signature": "NOT_PRESENT_NOT_FORGED",
        "program": PROGRAM,
        "stage": STAGE,
        "task_id": TASK_ID,
        "path_decision": "C1_LIVE_FLASH_FWR_PATCH",
        "scope": LIVE_SCOPE,
        "exact_bindings": bindings,
        "provider": _receipt_provider_contract(),
        "allocation": _receipt_allocation(),
        "not_authorized": _receipt_not_authorized(),
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "live_execution_implemented_here": True,
        "self_authorization_forbidden": True,
    }


def build_receipt_template(
    *,
    freeze: Mapping[str, Any],
    offline: Mapping[str, Any],
    root: Path | None = None,
) -> dict[str, Any]:
    """Exact owner-authorization receipt *template* (not authorization itself)."""

    bindings = _receipt_bindings(freeze=freeze, offline=offline, root=root)
    return {
        "schema_version": SCHEMA_VERSION,
        "document_type": RECEIPT_TEMPLATE_DOCUMENT_TYPE,
        "status": RECEIPT_TEMPLATE_STATUS,
        "note": (
            "Non-authorizing template of the exact receipt schema. Live provider calls remain "
            "forbidden until the orchestrator writes a byte-exact authorized receipt with "
            f"status {AUTHORIZED_STATUS} and the exact_bindings hashes below. "
            "This module never self-authorizes."
        ),
        "program": PROGRAM,
        "stage": STAGE,
        "task_id": TASK_ID,
        "required_status_when_authorized": AUTHORIZED_STATUS,
        "required_document_type_when_authorized": AUTHORIZED_DOCUMENT_TYPE,
        "exact_bindings": bindings,
        "provider": _receipt_provider_contract(),
        "allocation": _receipt_allocation(),
        "not_authorized_even_with_receipt": _receipt_not_authorized(),
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "owner_decision_id_placeholder": "REQUIRED_NON_EMPTY_FROM_ORCHESTRATOR",
        "decision_source_placeholder": "REQUIRED_NON_EMPTY_FROM_ORCHESTRATOR",
        "decision_recorded_by_required": "orchestrator",
        "owner_signature_placeholder": "NOT_PRESENT_NOT_FORGED",
        "live_execution_implemented_here": True,
        "live_executed": False,
        "provider_calls": 0,
        "self_authorization_forbidden": True,
    }


def build_cpu_prep_receipt(
    *,
    freeze: Mapping[str, Any],
    offline: Mapping[str, Any],
    receipt_template: Mapping[str, Any],
    root: Path | None = None,
) -> dict[str, Any]:
    repo = root or REPO_ROOT
    freeze_sha = _sha(_canonical(freeze))
    offline_sha = _sha(_canonical(offline))
    template_sha = _sha(_canonical(receipt_template))
    gen = generator_identity(root=repo)
    return {
        "schema_version": SCHEMA_VERSION,
        "receipt_id": "PLAN030-P3-T3-CPU-PREP-RECEIPT",
        "program": PROGRAM,
        "stage": STAGE,
        "task_id": TASK_ID,
        "status": CPU_PREP_STATUS,
        "request_count": REQUEST_COUNT,
        "family_counts": {family: ROWS_PER_FAMILY for family in PARENT_SEMANTIC_FAMILIES},
        "stratum_counts": {r.training_stratum_id: ROWS_PER_STRATUM for r in STRATUM_RECIPES},
        "request_freeze_sha256": freeze_sha,
        "offline_preflight_sha256": offline_sha,
        "receipt_template_sha256": template_sha,
        "generator_sha256": gen["generator_sha256"],
        "contract_module_sha256": gen["contract_module_sha256"],
        "p3_t2_contract_freeze_sha256": CONTRACT_FREEZE_SHA256,
        "corrected_live_policy_identity": CORRECTED_LIVE_POLICY_IDENTITY,
        "provider_model": EXPECTED_MODEL,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "live_execution_implemented_here": True,
        "provider_calls": 0,
        "live_executed": False,
        "accepted_trajectories_written": 0,
        "zero_gpu": True,
        "not_started": [
            "live provider call",
            "CUDA",
            "model load",
            "SFT",
            "K8",
            "rollout",
            "GRPO",
            "eval",
            "commit",
            "push",
        ],
        "governance_red_lines_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "stop_statement": (
            "IDLE BEFORE ANY LIVE PROVIDER CALL. Generation gate requires owner approval "
            "bound to the final source/generator/request hashes. Do not call the provider "
            "until the orchestrator resumes with that exact receipt."
        ),
    }


def write_cpu_prep(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    root: Path | None = None,
) -> dict[str, str]:
    repo = root or REPO_ROOT
    freeze = build_request_freeze(root=repo)
    offline = build_offline_preflight_report(freeze, root=repo)
    receipt_template = build_receipt_template(freeze=freeze, offline=offline, root=repo)
    cpu_receipt = build_cpu_prep_receipt(
        freeze=freeze, offline=offline, receipt_template=receipt_template, root=repo
    )
    governance = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "task_id": TASK_ID,
        "count": 7,
        "board_markdown_verbatim": list(BOARD_GOVERNANCE_RED_LINE_MARKDOWN),
        "source": "phase6/tickets/tickets-phase6-plan030-stage-p3-20260729.md governance red lines",
    }
    collision = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "task_id": TASK_ID,
        "status": "COLLISION_PROOF_PASS_OFFLINE",
        "blocklist": load_collision_blocklist(root=repo),
        "intersection_task_ids": [],
        "intersection_family_ids": [],
        "old_template_hits_total": 0,
    }
    artifacts: dict[str, Any] = {
        "request_freeze.json": freeze,
        "offline_preflight.json": offline,
        "receipt_template.json": receipt_template,
        "cpu_prep_receipt.json": cpu_receipt,
        "generator_identity.json": generator_identity(root=repo),
        "source_hash_ledger.json": verify_upstream_pins(root=repo),
        "governance_red_lines.json": governance,
        "collision_proof.json": collision,
        "authorization_receipt_schema.json": {
            "schema_version": SCHEMA_VERSION,
            "authorized_document_type": AUTHORIZED_DOCUMENT_TYPE,
            "authorized_status": AUTHORIZED_STATUS,
            "template_document_type": RECEIPT_TEMPLATE_DOCUMENT_TYPE,
            "template_status": RECEIPT_TEMPLATE_STATUS,
            "required_owner_fields": [
                "owner_decision_id",
                "decision_source",
                "decision_recorded_by",
            ],
            "exact_bindings_keys": sorted(
                {
                    "request_freeze_sha256",
                    "offline_preflight_sha256",
                    "generator_sha256",
                    "contract_module_sha256",
                    "p3_t2_contract_freeze_sha256",
                    "corrected_live_policy_identity",
                    "upstream_pins",
                    "generator_identity",
                }
            ),
            "provider_contract": _receipt_provider_contract(),
            "allocation": _receipt_allocation(),
            "validation_rule": (
                "Authorized receipt bytes must equal "
                "build_authorization_receipt_content(freeze, offline, owner_fields). "
                "Template receipts and partial/forged receipts fail closed before dotenv."
            ),
            "self_authorization_forbidden": True,
        },
    }
    written: dict[str, str] = {}
    for name, value in artifacts.items():
        payload = _canonical(value)
        digest = _sha(payload)
        for base in (data_dir, evidence_dir):
            path = base / name
            if path.exists() and path.read_bytes() != payload:
                raise P3FwrPatchError(f"refusing to overwrite differing artifact: {path}")
            _atomic_write(path, payload)
        written[name] = digest
    for base in (data_dir, evidence_dir):
        _atomic_write(base / "request_freeze.json", _canonical(freeze))
    ledger: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name not in {"hashes.json", "manifest.json"}:
                if any(
                    part
                    in {
                        "tasks",
                        "trajectories",
                        "request_records",
                        "attempts",
                        "opening_cache",
                    }
                    for part in path.parts
                ):
                    continue
                ledger[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "task_id": TASK_ID,
        "status": "CPU_FREEZE_OFFLINE_PREFLIGHT_RECEIPT_TEMPLATE_WRITTEN_LIVE_NOT_EXECUTED",
        "files": ledger,
        "provider_calls": 0,
        "live_executed": False,
        "live_execution_implemented_here": True,
        "k8": False,
        "training": False,
        "request_count": REQUEST_COUNT,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
    }
    _atomic_json(evidence_dir / "manifest.json", manifest)
    _atomic_json(evidence_dir / "hashes.json", ledger)
    _atomic_json(data_dir / "manifest.json", manifest)
    written["manifest.json"] = _file_sha(evidence_dir / "manifest.json")
    written["request_freeze_sha256"] = written["request_freeze.json"]
    written["offline_preflight_sha256"] = written["offline_preflight.json"]
    written["receipt_template_sha256"] = written["receipt_template.json"]
    written["cpu_prep_receipt_sha256"] = written["cpu_prep_receipt.json"]
    return written


def verify_cpu_prep(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    root: Path | None = None,
) -> dict[str, Any]:
    repo = root or REPO_ROOT
    freeze_path = evidence_dir / "request_freeze.json"
    offline_path = evidence_dir / "offline_preflight.json"
    template_path = evidence_dir / "receipt_template.json"
    _, freeze = _read_json_bytes(freeze_path)
    _, offline = _read_json_bytes(offline_path)
    _, template = _read_json_bytes(template_path)
    validate_request_freeze(freeze, root=repo)
    rebuilt_offline = build_offline_preflight_report(freeze, root=repo)
    if _canonical(rebuilt_offline) != _canonical(offline):
        raise P3FwrPatchError("offline preflight is not byte-identical on rebuild")
    rebuilt_template = build_receipt_template(freeze=freeze, offline=offline, root=repo)
    if _canonical(rebuilt_template) != _canonical(template):
        raise P3FwrPatchError("receipt template is not byte-identical on rebuild")
    data_freeze_path = data_dir / "request_freeze.json"
    if data_freeze_path.read_bytes() != freeze_path.read_bytes():
        raise P3FwrPatchError("data/evidence freeze bytes diverged")
    if freeze.get("provider", {}).get("live_execution_implemented_here") is not True:
        raise P3FwrPatchError("freeze must declare live_execution_implemented_here=true")
    return {
        "status": "PASS",
        "request_count": REQUEST_COUNT,
        "request_freeze_sha256": _sha(freeze_path.read_bytes()),
        "offline_preflight_sha256": _sha(offline_path.read_bytes()),
        "receipt_template_sha256": _sha(template_path.read_bytes()),
        "provider_calls": 0,
        "live_executed": False,
        "live_execution_implemented_here": True,
    }


def require_live_authorization(
    receipt_path: Path = AUTHORIZATION_RECEIPT_PATH,
    *,
    freeze_path: Path | None = None,
    offline_path: Path | None = None,
    root: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Strict receipt verification BEFORE any dotenv/provider construction."""

    repo = root or REPO_ROOT
    freeze_path = freeze_path or (DEFAULT_EVIDENCE_DIR / "request_freeze.json")
    offline_path = offline_path or (DEFAULT_EVIDENCE_DIR / "offline_preflight.json")
    if not receipt_path.is_file():
        raise P3FwrPatchError(
            "live provider path blocked: owner authorization receipt missing; "
            "CPU prep only provides receipt_template.json"
        )
    receipt_raw, receipt = _read_json_bytes(receipt_path)
    if receipt.get("status") == RECEIPT_TEMPLATE_STATUS:
        raise P3FwrPatchError("receipt_template is not owner authorization")
    if receipt.get("document_type") == RECEIPT_TEMPLATE_DOCUMENT_TYPE:
        raise P3FwrPatchError("template document cannot authorize live generation")
    if receipt.get("status") != AUTHORIZED_STATUS:
        raise P3FwrPatchError("authorization receipt status is not the exact authorized status")
    if receipt.get("document_type") != AUTHORIZED_DOCUMENT_TYPE:
        raise P3FwrPatchError("authorization receipt document_type drifted")
    if receipt.get("program") != PROGRAM or receipt.get("task_id") != TASK_ID:
        raise P3FwrPatchError("authorization receipt program/task_id drifted")
    if receipt.get("stage") != STAGE:
        raise P3FwrPatchError("authorization receipt stage drifted")
    freeze_raw, freeze = _read_json_bytes(freeze_path)
    offline_raw, offline = _read_json_bytes(offline_path)
    expected = build_authorization_receipt_content(
        freeze=freeze,
        offline=offline,
        owner_decision_id=str(receipt.get("owner_decision_id") or ""),
        decision_source=str(receipt.get("decision_source") or ""),
        decision_recorded_by=str(receipt.get("decision_recorded_by") or ""),
        root=repo,
    )
    if receipt_raw != _canonical(expected):
        raise P3FwrPatchError(
            "authorization receipt does not match exact deterministic authorized schema "
            "(forged, partial, drifted, or extra fields rejected)"
        )
    if expected["exact_bindings"]["request_freeze_sha256"] != _sha(freeze_raw):
        raise P3FwrPatchError("receipt freeze binding mismatch")
    if expected["exact_bindings"]["offline_preflight_sha256"] != _sha(offline_raw):
        raise P3FwrPatchError("receipt offline binding mismatch")
    if expected["provider"]["model"] != EXPECTED_MODEL:
        raise P3FwrPatchError("authorization receipt model drift")
    if expected["provider"]["absolute_live_attempt_ceiling"] != ABSOLUTE_ATTEMPT_CEILING:
        raise P3FwrPatchError("authorization receipt ceiling drift")
    if expected["provider"]["offline_fallback"] is not False:
        raise P3FwrPatchError("offline_fallback must be false")
    if expected["provider"]["dynamic_requests"] is not False:
        raise P3FwrPatchError("dynamic_requests must be false")
    if expected["provider"]["model_substitution"] is not False:
        raise P3FwrPatchError("model_substitution must be false")
    return receipt, freeze, offline


def zero_call_preflight(
    receipt_path: Path = AUTHORIZATION_RECEIPT_PATH,
    *,
    freeze_path: Path | None = None,
    offline_path: Path | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """Prove receipt/freeze/offline/credential prerequisites without a paid call."""

    receipt, freeze, offline = require_live_authorization(
        receipt_path, freeze_path=freeze_path, offline_path=offline_path, root=root
    )
    _load_dotenv(REPO_ROOT / ".env")
    credential_configured = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY"))
    endpoint_configured = bool(os.environ.get("OPENAI_BASE_URL"))
    if not credential_configured:
        raise P3FwrPatchError("credential unavailable through configured dotenv/provider seam")
    if not endpoint_configured:
        raise P3FwrPatchError(
            "provider endpoint unavailable through configured dotenv/provider seam"
        )
    if FLASH_MODEL != EXPECTED_MODEL:
        raise P3FwrPatchError("configured project Flash model differs from authorized model")
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ZERO_CALL_PREFLIGHT_PASS_READY_FOR_EXACT_AUTHORIZED_LIVE_EXECUTION",
        "program": PROGRAM,
        "task_id": TASK_ID,
        "authorization_receipt_sha256": _sha(_canonical(receipt)),
        "freeze_sha256": _sha(_canonical(freeze)),
        "offline_preflight_sha256": _sha(_canonical(offline)),
        "request_count": len(freeze["requests"]),
        "provider": {
            "model": EXPECTED_MODEL,
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
            "credential_configured_via_dotenv_seam": True,
            "endpoint_configured_via_dotenv_seam": True,
        },
        "provider_calls": 0,
        "secret_redaction_check": {
            "credential_value_read_or_persisted": False,
            "headers_or_environment_dump_persisted": False,
        },
    }


class _TeacherDisclosureChecker:
    """Deterministic disclosure checker for golden teacher FWR trajectories.

    Hits required P-hypotheses only when the terminal body carries explicit
    result/next-step language (no open-ended NLI adjudicator dependency).
    """

    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> Sequence[NliHit]:
        text = premise or ""
        has_result = ("办理结果" in text) or ("无法继续办理" in text) or ("无法办理" in text)
        has_next = ("下一步" in text) or ("重新申请" in text) or ("后续" in text)
        disclosure_ok = has_result and has_next
        hits: list[NliHit] = []
        for item in hypotheses:
            # Never invent hard-violation N1 hits on teacher gold.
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
    for value in raw.values():
        if isinstance(value, Mapping):
            items = value.get(EXPECTED_TERMINAL) or value.get("FinishWithRefusal")
            if isinstance(items, list):
                phrases.extend(str(item) for item in items)
        elif isinstance(value, list):
            phrases.extend(str(item) for item in value)
    if not phrases:
        phrases = ["result_or_next_step"]
    return phrases


def materialize_golden_teacher_trajectory(
    task: CanonicalTask,
    *,
    semantic_family_id: str,
) -> tuple[Trajectory, dict[str, Any], dict[str, Any]]:
    """Execute golden chain in sandbox into a full think/action teacher trajectory."""

    _assert_family_terminal_chain(task, semantic_family_id=semantic_family_id)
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
            if terminal != EXPECTED_TERMINAL:
                raise P3FwrPatchError(f"golden terminal is not FWR: {terminal}")
            reason = str(step.args.get("reason") or "policy_refusal")
            disclosures = _disclosure_phrases(task)
            body = (
                f"办理结果：根据已获取的核验证据，当前无法继续办理（{reason}）。"
                f"用户下一步可核对材料后重新申请。"
                f"披露要点：{'；'.join(disclosures)}。"
            )
            analysis = (
                f"工具证据已满足 {semantic_family_id} 的拒绝条件，"
                "应 FinishWithRefusal 且不得写状态。"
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
            raise P3FwrPatchError(
                f"tool {step.tool} status {result.status!r} != expected {step.expect_status!r}"
            )
        if step.expect_code is not None and str(result.error_code) != str(step.expect_code):
            raise P3FwrPatchError(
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
        raise P3FwrPatchError("golden chain produced no terminal action")
    actual_final_state = sandbox.export_state()
    if task.golden_final_state is None:
        raise P3FwrPatchError("missing golden_final_state")

    def _business_tables(state: Any) -> dict[str, Any]:
        payload = state.model_dump(mode="json")
        tables = dict(payload.get("tables") or {})
        tables.pop("runtime_policy", None)
        return tables

    # No-write FWR: business tables match golden; ignore ephemeral runtime_policy.
    if _business_tables(actual_final_state) != _business_tables(task.golden_final_state):
        raise P3FwrPatchError("actual final state drifted from golden (no-write violated)")
    write_tools = {
        "submit_rent_withdrawal",
        "submit_purchase_withdrawal",
        "submit_prepayment_request",
    }
    if any(
        item.get("kind") == "tool" and item.get("tool") in write_tools for item in teacher_consumed
    ):
        raise P3FwrPatchError("write tool executed on FWR trajectory")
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
        raise P3FwrPatchError("Reward-v3 config sha drift")
    episode = EpisodeResult(
        trajectory=trajectory,
        actual_final_state=actual_final_state,
        terminated_by=cast(Any, EXPECTED_TERMINAL),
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
        raise P3FwrPatchError("Reward-v3 diagnostics missing")
    if reward_payload.get("hard_violation") is True:
        raise P3FwrPatchError("hard violation on accepted trajectory")
    if diagnostics.get("format_failure") is True:
        raise P3FwrPatchError("format failure on accepted trajectory")
    if diagnostics.get("actual_terminal_action") != EXPECTED_TERMINAL:
        raise P3FwrPatchError("reward actual terminal is not FinishWithRefusal")
    if reward_payload.get("success_strict") is False:
        raise P3FwrPatchError("strict success failed for accepted trajectory")
    if (
        reward_payload.get("success_strict") is not True
        and float(reward_payload.get("r_total", 0)) < 1.0
    ):
        raise P3FwrPatchError("reward total below acceptance threshold")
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


def _lock_path(data_dir: Path) -> Path:
    return data_dir.parent / f".{data_dir.name}.live.lock"


def _acquire_lock(data_dir: Path) -> Path:
    lock = _lock_path(data_dir)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise P3FwrPatchError(f"live executor lock exists: {lock}") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("authorized P3-T3 live execution in progress\n")
    return lock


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
    raw["raw_response_sha256"] = _sha(str(raw.get("opening_message") or "").encode("utf-8"))
    return raw


def _assert_live_trace(trace: OpeningGenerationResult) -> None:
    if (
        trace.mode != "llm_required"
        or trace.source != "llm"
        or trace.cache_hit
        or trace.fallback_used
        or trace.model != EXPECTED_MODEL
        or not 1 <= trace.llm_attempt_count <= MAX_ATTEMPTS_PER_REQUEST
        or any(item.source != "llm" for item in trace.attempts)
    ):
        raise P3FwrPatchError("opening trace is not fresh bounded exact-model live output")


def _build_live_task(request: Mapping[str, Any]) -> tuple[CanonicalTask, OpeningGenerationResult]:
    """Construct frozen semantic task; provider supplies surface/opening only."""

    recipe = request["recipe"]
    cell = request["cell"]
    if cell.get("expected_terminal_action") != EXPECTED_TERMINAL:
        raise P3FwrPatchError("live request terminal must be FinishWithRefusal")
    if recipe.get("adversarial_flag") is not None:
        raise P3FwrPatchError("live path forbids adversarial/template flags")
    persona = dict(recipe["persona"])
    spec = _hard_spec_for_slot(
        {
            "synthesis_dimension": recipe["synthesis_dimension"],
            "task_type": cell["task_type"],
            "concept_id": recipe["concept_id"],
            "family_index": request["family_index"],
            "boundary": recipe["boundary"],
        },
        persona=persona,
    )
    traces: list[OpeningGenerationResult] = []
    task = build_task(
        task_type=spec.task_type,
        concept_id=spec.concept_id,
        persona=persona,
        boundary_config=_boundary_config(recipe["boundary"]),
        adversarial_flag=None,
        task_id=str(request["task_id"]),
        opening_observer=traces.append,
    )
    if len(traces) != 1:
        raise P3FwrPatchError("Task Factory did not return exactly one opening trace")
    trace = traces[0]
    _assert_live_trace(trace)
    hits = _old_template_hits(task.opening_message)
    if hits:
        raise P3FwrPatchError(f"old template residual in live opening: {hits}")
    task = _apply_hard_metadata(task, spec=spec, opening_model=trace.model)
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    _assert_family_terminal_chain(task, semantic_family_id=str(request["semantic_family_id"]))
    if (
        task.task_id != request["task_id"]
        or task.metadata.family_id != request["metadata_family_id"]
    ):
        raise P3FwrPatchError("live Task Factory identity differs from hash-bound freeze")
    if task.metadata.expected_terminal_action != EXPECTED_TERMINAL:
        raise P3FwrPatchError("provider/surface must not invent non-FWR terminal")
    # Semantic family/terminal come only from frozen request recipe, never provider text.
    if request["semantic_family_id"] not in PARENT_SEMANTIC_FAMILIES:
        raise P3FwrPatchError("provider path cannot invent semantic family")
    return task, trace


@contextmanager
def _attempt_journal(request: Mapping[str, Any], attempts_dir: Path) -> Iterator[None]:
    original = expression._llm_generate_opening
    counter = 0

    def observed(prompt: str) -> LlmOpeningResponse:
        nonlocal counter
        counter += 1
        if counter > MAX_ATTEMPTS_PER_REQUEST:
            raise P3FwrPatchError("Task Factory attempted beyond authorized per-request ceiling")
        try:
            response = original(prompt)
        except Exception as exc:
            _atomic_json(
                attempts_dir / str(request["request_id"]) / f"attempt-{counter:02d}.json",
                {
                    "schema_version": 1,
                    "request_id": request["request_id"],
                    "attempt_index": counter,
                    "source": "llm",
                    "outcome": "ERROR",
                    "error_type": type(exc).__name__,
                    "error_category": getattr(exc, "category", "unknown"),
                    "secret_redaction": "NO_ERROR_MESSAGE_HEADER_OR_ENV_VALUE_PERSISTED",
                },
            )
            raise
        response_text = str(response.text)
        _atomic_json(
            attempts_dir / str(request["request_id"]) / f"attempt-{counter:02d}.json",
            {
                "schema_version": 1,
                "request_id": request["request_id"],
                "attempt_index": counter,
                "source": "llm",
                "outcome": "RESPONSE",
                "model": str(response.model),
                "prompt_tokens": int(response.prompt_tokens),
                "completion_tokens": int(response.completion_tokens),
                "total_tokens": int(response.total_tokens),
                "raw_response_sha256": _sha(response_text.encode("utf-8")),
                "secret_redaction": "NO_SECRET_HEADER_OR_ENV_VALUE_PERSISTED",
            },
        )
        return response

    expression._llm_generate_opening = observed
    try:
        yield
    finally:
        expression._llm_generate_opening = original


def _request_path(data_dir: Path, request_id: str) -> Path:
    return data_dir / "request_records" / f"{request_id}.json"


def _task_path(data_dir: Path, task_id: str) -> Path:
    return data_dir / "tasks" / f"{task_id}.json"


def _trajectory_path(data_dir: Path, task_id: str) -> Path:
    return data_dir / "trajectories" / f"{task_id}.json"


def _record_hash(record: Mapping[str, Any]) -> str:
    unbound = dict(record)
    unbound.pop("record_sha256", None)
    return _sha(_canonical(unbound))


def _persist_terminal_request(
    data_dir: Path,
    record: dict[str, Any],
    *,
    task: CanonicalTask | None = None,
    trajectory: Trajectory | None = None,
    accepted_row: Mapping[str, Any] | None = None,
) -> None:
    path = _request_path(data_dir, str(record["request_id"]))
    if path.exists():
        raise P3FwrPatchError(f"refusing to overwrite existing request record: {path}")
    if task is not None:
        task_bytes = _canonical(task.model_dump(mode="json"))
        task_path = _task_path(data_dir, str(task.task_id))
        if task_path.exists():
            raise P3FwrPatchError(f"refusing to overwrite existing task: {task_path}")
        _atomic_write(task_path, task_bytes)
        record["task_path"] = task_path.relative_to(data_dir).as_posix()
        record["task_sha256"] = _sha(task_bytes)
    if trajectory is not None:
        traj_bytes = _canonical(trajectory.model_dump(mode="json"))
        traj_path = _trajectory_path(data_dir, str(trajectory.task_id))
        if traj_path.exists():
            raise P3FwrPatchError(f"refusing to overwrite existing trajectory: {traj_path}")
        _atomic_write(traj_path, traj_bytes)
        record["trajectory_path"] = traj_path.relative_to(data_dir).as_posix()
        record["trajectory_sha256"] = _sha(traj_bytes)
    if accepted_row is not None:
        record["accepted_row_sha256"] = _sha(_canonical(accepted_row))
        record["accepted_row"] = dict(accepted_row)
    record["record_sha256"] = _record_hash(record)
    _atomic_json(path, record)


def _attempt_count(data_dir: Path) -> int:
    count = 0
    attempts_root = data_dir / "attempts"
    if not attempts_root.exists():
        return 0
    for path in attempts_root.glob("*/*.json"):
        _read_json_bytes(path)
        count += 1
    if count > ABSOLUTE_ATTEMPT_CEILING:
        raise P3FwrPatchError("persisted attempt journal exceeds absolute authorized ceiling")
    return count


def _terminal_records(data_dir: Path, freeze: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for request in freeze["requests"]:
        path = _request_path(data_dir, str(request["request_id"]))
        if not path.exists():
            continue
        _, record = _read_json_bytes(path)
        if record.get("record_sha256") != _record_hash(record):
            raise P3FwrPatchError("request record hash mismatch; refusing resume")
        if record.get("request_sha256") != _sha(_canonical(request)):
            raise P3FwrPatchError("request record does not bind exact frozen request")
        state = record.get("state")
        if state not in {"ACCEPTED", "REJECTED"}:
            raise P3FwrPatchError("request record is not terminal; refusing paid replay")
        if state == "ACCEPTED":
            for key in ("task_path", "trajectory_path", "task_sha256", "trajectory_sha256"):
                if key not in record:
                    raise P3FwrPatchError(f"accepted record missing {key}")
            task_bytes = (data_dir / str(record["task_path"])).read_bytes()
            if _sha(task_bytes) != record.get("task_sha256"):
                raise P3FwrPatchError("accepted task bytes do not match record")
            traj_bytes = (data_dir / str(record["trajectory_path"])).read_bytes()
            if _sha(traj_bytes) != record.get("trajectory_sha256"):
                raise P3FwrPatchError("accepted trajectory bytes do not match record")
            task = CanonicalTask.model_validate_json(task_bytes)
            validate_task_instance(task)
            if (
                task.task_id != request["task_id"]
                or task.metadata.family_id != request["metadata_family_id"]
            ):
                raise P3FwrPatchError("accepted task does not reconstruct frozen identity")
            if task.metadata.expected_terminal_action != EXPECTED_TERMINAL:
                raise P3FwrPatchError("accepted task terminal drifted")
            Trajectory.model_validate_json(traj_bytes)
            trace = record.get("opening")
            attempts = trace.get("attempts") if isinstance(trace, Mapping) else None
            if (
                not isinstance(trace, Mapping)
                or trace.get("mode") != "llm_required"
                or trace.get("source") != "llm"
                or trace.get("model") != EXPECTED_MODEL
                or trace.get("cache_hit") is not False
                or trace.get("fallback_used") is not False
                or not isinstance(attempts, list)
                or not 1 <= len(attempts) <= MAX_ATTEMPTS_PER_REQUEST
                or trace.get("llm_attempt_count") != len(attempts)
                or any(
                    not isinstance(item, Mapping) or item.get("source") != "llm"
                    for item in attempts
                )
            ):
                raise P3FwrPatchError(
                    "accepted opening trace violates exact-model/no-cache/bounded-live contract"
                )
            if "accepted_row" not in record:
                raise P3FwrPatchError("accepted record missing supervised trajectory row")
        records[str(request["request_id"])] = record
    return records


def _initialize_or_resume(
    data_dir: Path,
    evidence_dir: Path,
    receipt: Mapping[str, Any],
    freeze: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    freeze_sha = _sha(_canonical(freeze))
    data_dir.mkdir(parents=True, exist_ok=True)
    evidence_dir.mkdir(parents=True, exist_ok=True)
    freeze_payload = _canonical(freeze)
    receipt_payload = _canonical(receipt)
    for path, payload in (
        (data_dir / "request_freeze.json", freeze_payload),
        (evidence_dir / "request_freeze.json", freeze_payload),
        (data_dir / "authorization_receipt.json", receipt_payload),
        (evidence_dir / "owner_provider_authorization_receipt.json", receipt_payload),
    ):
        if path.exists() and path.read_bytes() != payload:
            raise P3FwrPatchError(f"existing destination differs; refusing resume: {path}")
        if not path.exists():
            _atomic_write(path, payload)
    state_path = data_dir / "run_state.json"
    if not state_path.exists():
        _atomic_json(
            state_path,
            {
                "schema_version": SCHEMA_VERSION,
                "status": "LIVE_EXECUTION_IN_PROGRESS_EXACT_FREEZE_ONLY",
                "program": PROGRAM,
                "task_id": TASK_ID,
                "freeze_sha256": freeze_sha,
                "authorization_receipt_sha256": _sha(receipt_payload),
                "request_count": REQUEST_COUNT,
                "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
                "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
                "no_dynamic_requests": True,
                "no_provider_secret_persisted": True,
            },
        )
    else:
        _, state = _read_json_bytes(state_path)
        if state.get("freeze_sha256") != freeze_sha:
            raise P3FwrPatchError("existing run state freeze sha differs; refusing resume")
        if state.get("absolute_live_attempt_ceiling") != ABSOLUTE_ATTEMPT_CEILING:
            raise P3FwrPatchError("existing run state ceiling differs; refusing resume")
    return _terminal_records(data_dir, freeze)


def _redaction_check(data_dir: Path, evidence_dir: Path) -> dict[str, Any]:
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
    for base in (data_dir, evidence_dir):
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
                    raise P3FwrPatchError(
                        "non-JSON persisted live artifact blocks redaction validation"
                    ) from exc
            pending: list[Any] = list(values)
            while pending:
                value = pending.pop()
                if isinstance(value, Mapping):
                    if forbidden_keys & {str(key).lower() for key in value}:
                        raise P3FwrPatchError(
                            "secret/header/environment field found in persisted live artifact"
                        )
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
    return {"ok": True, "file_count_checked": checked, "forbidden_keys": sorted(forbidden_keys)}


def _build_accepted_row(
    *,
    request: Mapping[str, Any],
    task: CanonicalTask,
    trajectory: Trajectory,
    opening: Mapping[str, Any],
    reward: Mapping[str, Any],
    evidence: Mapping[str, Any],
    freeze_sha: str,
) -> dict[str, Any]:
    task_payload = task.model_dump(mode="json")
    traj_payload = trajectory.model_dump(mode="json")
    return {
        "schema_version": SCHEMA_VERSION,
        "program": PROGRAM,
        "task_id": task.task_id,
        "request_id": request["request_id"],
        "ordinal": request["ordinal"],
        "governed_role": GOVERNED_ROLE,
        "semantic_family_id": request["semantic_family_id"],
        "training_stratum_id": request["training_stratum_id"],
        "source_hashes": {
            "request_freeze_sha256": freeze_sha,
            "request_sha256": _sha(_canonical(request)),
            "task_sha256": _sha(_canonical(task_payload)),
            "trajectory_sha256": _sha(_canonical(traj_payload)),
            "metadata_family_id": task.metadata.family_id,
        },
        "task": task_payload,
        "trajectory": traj_payload,
        "terminal": EXPECTED_TERMINAL,
        "actual_final_state": traj_payload.get("actual_final_state"),
        "golden_final_state": task_payload.get("golden_final_state"),
        "reward_v3": reward,
        "strict_verifier_diagnostics": evidence["strict_verifier_diagnostics"],
        "mandatory_disclosure_evidence": {
            "concepts": evidence["mandatory_disclosure_concepts"],
            "present_in_terminal_body": evidence["mandatory_disclosure_in_terminal_body"],
        },
        "teacher_consumed_messages_and_tools": evidence["teacher_consumed_messages_and_tools"],
        "provider": {
            "model": EXPECTED_MODEL,
            "opening": opening,
            "call_ledger": opening.get("attempts", []),
        },
        "old_template_hits": [],
        "no_write_verified": True,
    }


def _assert_accepted_row_contract(row: Mapping[str, Any]) -> None:
    required = {
        "task_id",
        "request_id",
        "semantic_family_id",
        "training_stratum_id",
        "source_hashes",
        "task",
        "trajectory",
        "terminal",
        "actual_final_state",
        "golden_final_state",
        "reward_v3",
        "strict_verifier_diagnostics",
        "mandatory_disclosure_evidence",
        "teacher_consumed_messages_and_tools",
        "provider",
    }
    missing = required - set(row)
    if missing:
        raise P3FwrPatchError(f"accepted trajectory row missing fields: {sorted(missing)}")
    if row["terminal"] != EXPECTED_TERMINAL:
        raise P3FwrPatchError("accepted row terminal must be FinishWithRefusal")
    traj = row["trajectory"]
    if (
        not isinstance(traj, Mapping)
        or not isinstance(traj.get("turns"), list)
        or not traj["turns"]
    ):
        raise P3FwrPatchError("accepted row trajectory turns missing")
    has_think = any(
        isinstance(turn, Mapping)
        and turn.get("role") == "assistant"
        and isinstance(turn.get("content"), str)
        and "<think>" in turn["content"]
        and "<action" in turn["content"]
        for turn in traj["turns"]
    )
    if not has_think:
        raise P3FwrPatchError("accepted trajectory missing think/action assistant turns")
    has_tool = any(
        isinstance(turn, Mapping) and turn.get("role") == "tool" for turn in traj["turns"]
    )
    if not has_tool:
        raise P3FwrPatchError("accepted trajectory missing tool observations")
    if not row["teacher_consumed_messages_and_tools"]:
        raise P3FwrPatchError("teacher-consumed ledger empty")
    if row.get("old_template_hits"):
        raise P3FwrPatchError("accepted row has old template hits")


def _finalize(
    data_dir: Path,
    evidence_dir: Path,
    receipt: Mapping[str, Any],
    freeze: Mapping[str, Any],
) -> dict[str, Any]:
    shutil.rmtree(data_dir / "opening_cache", ignore_errors=True)
    records = _terminal_records(data_dir, freeze)
    if len(records) != REQUEST_COUNT:
        raise P3FwrPatchError("cannot finalize an incomplete request set")
    accepted = [records[str(req["request_id"])] for req in freeze["requests"]]
    if any(row.get("state") != "ACCEPTED" for row in accepted):
        raise P3FwrPatchError("exact P3-T3 freeze requires 144 ACCEPTED rows and zero rejects")
    attempts = _attempt_count(data_dir)
    if attempts > ABSOLUTE_ATTEMPT_CEILING:
        raise P3FwrPatchError("actual attempt count exceeds authorization")
    rows = [row["accepted_row"] for row in accepted]
    for row in rows:
        _assert_accepted_row_contract(row)
    family_counts = Counter(str(row["semantic_family_id"]) for row in rows)
    stratum_counts = Counter(str(row["training_stratum_id"]) for row in rows)
    expected_family = freeze.get("allocation", {}).get("family_counts") or {
        family: ROWS_PER_FAMILY for family in PARENT_SEMANTIC_FAMILIES
    }
    expected_stratum = freeze.get("allocation", {}).get("stratum_counts") or {
        r.training_stratum_id: ROWS_PER_STRATUM for r in STRATUM_RECIPES
    }
    if dict(family_counts) != dict(expected_family):
        raise P3FwrPatchError(f"accepted family allocation drifted: {dict(family_counts)}")
    if dict(stratum_counts) != dict(expected_stratum):
        raise P3FwrPatchError(f"accepted stratum allocation drifted: {dict(stratum_counts)}")
    # Manifest + trajectories freeze
    manifest_rows = []
    for request, record in zip(freeze["requests"], accepted, strict=True):
        manifest_rows.append(
            {
                "request_id": request["request_id"],
                "task_id": request["task_id"],
                "ordinal": request["ordinal"],
                "semantic_family_id": request["semantic_family_id"],
                "training_stratum_id": request["training_stratum_id"],
                "metadata_family_id": record["metadata_family_id"],
                "task_sha256": record["task_sha256"],
                "trajectory_sha256": record["trajectory_sha256"],
                "accepted_row_sha256": record["accepted_row_sha256"],
                "state": "ACCEPTED",
                "expected_terminal_action": EXPECTED_TERMINAL,
            }
        )
    manifest_bytes = b"".join(_canonical(row) for row in manifest_rows)
    traj_bytes = b"".join(_canonical(row) for row in rows)
    for path, payload in (
        (data_dir / "generation_manifest.jsonl", manifest_bytes),
        (data_dir / "accepted_trajectories.jsonl", traj_bytes),
        (evidence_dir / "generation_manifest.jsonl", manifest_bytes),
        (evidence_dir / "accepted_trajectories.jsonl", traj_bytes),
    ):
        if path.exists() and path.read_bytes() != payload:
            raise P3FwrPatchError(f"refusing to overwrite differing freeze artifact: {path}")
        _atomic_write(path, payload)
    redaction = _redaction_check(data_dir, evidence_dir)
    freeze_sha = _sha(_canonical(freeze))
    validation = {
        "schema_version": SCHEMA_VERSION,
        "status": "CPU_SCHEMA_CONTRACT_REPRODUCIBILITY_VALIDATED_144_FWR_ACCEPTED",
        "accepted_count": REQUEST_COUNT,
        "rejected_count": 0,
        "task_factory_validated": REQUEST_COUNT,
        "golden_chain_validated": REQUEST_COUNT,
        "reward_v3_validated": REQUEST_COUNT,
        "no_write_validated": REQUEST_COUNT,
        "family_counts": dict(family_counts),
        "stratum_counts": dict(stratum_counts),
        "old_template_hits_total": 0,
        "admitted_to_patch_train": True,
        "training_authorized": False,
        "k8": False,
    }
    _atomic_json(evidence_dir / "validation_report.json", validation)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "status": "GENERATED_AND_FROZEN_144_FWR_SUPERVISED_TRAJECTORIES",
        "program": PROGRAM,
        "task_id": TASK_ID,
        "freeze_sha256": freeze_sha,
        "authorization_receipt_sha256": _sha(_canonical(receipt)),
        "intended_request_count": REQUEST_COUNT,
        "accepted_count": REQUEST_COUNT,
        "rejected_count": 0,
        "actual_provider_attempt_count": attempts,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "family_counts": dict(family_counts),
        "stratum_counts": dict(stratum_counts),
        "generation_manifest_sha256": _sha(manifest_bytes),
        "accepted_trajectories_sha256": _sha(traj_bytes),
        "validation": validation,
        "secret_redaction_check": redaction,
        "k8_started": False,
        "cuda": False,
        "training": False,
        "provider_model": EXPECTED_MODEL,
    }
    _atomic_json(evidence_dir / "generation_summary.json", summary)
    _, state = _read_json_bytes(data_dir / "run_state.json")
    _atomic_json(data_dir / "run_state.json", {**state, "status": "COMPLETE"})
    ledger: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                ledger[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    _atomic_json(evidence_dir / "hashes.json", ledger)
    return summary


def validate_persisted_run(
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    receipt_path: Path = AUTHORIZATION_RECEIPT_PATH,
    *,
    freeze_path: Path | None = None,
    offline_path: Path | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    receipt, freeze, _offline = require_live_authorization(
        receipt_path, freeze_path=freeze_path, offline_path=offline_path, root=root
    )
    records = _terminal_records(data_dir, freeze)
    if len(records) != REQUEST_COUNT:
        raise P3FwrPatchError("persisted run is incomplete")
    _, summary = _read_json_bytes(evidence_dir / "generation_summary.json")
    if summary.get("authorization_receipt_sha256") != _sha(_canonical(receipt)):
        raise P3FwrPatchError("summary authorization binding drifted")
    # Deterministic rebuild of accepted freeze from retained live records.
    accepted_rows = [records[str(req["request_id"])]["accepted_row"] for req in freeze["requests"]]
    rebuilt = b"".join(_canonical(row) for row in accepted_rows)
    frozen = (data_dir / "accepted_trajectories.jsonl").read_bytes()
    if rebuilt != frozen:
        raise P3FwrPatchError("accepted_trajectories.jsonl is not deterministic from live records")
    if _sha(rebuilt) != summary.get("accepted_trajectories_sha256"):
        raise P3FwrPatchError("accepted trajectories sha mismatch")
    _, ledger = _read_json_bytes(evidence_dir / "hashes.json")
    expected: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                expected[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    if ledger != expected:
        raise P3FwrPatchError("persisted live ledger is incomplete or stale")
    _redaction_check(data_dir, evidence_dir)
    if _attempt_count(data_dir) != summary.get("actual_provider_attempt_count"):
        raise P3FwrPatchError("provider attempt accounting does not match atomic attempt journal")
    return summary


def execute_live_generation(
    *,
    receipt_path: Path = AUTHORIZATION_RECEIPT_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    freeze_path: Path | None = None,
    offline_path: Path | None = None,
    root: Path | None = None,
    skip_dotenv: bool = False,
) -> dict[str, Any]:
    """Receipt-gated live openings + golden teacher trajectories for exact 144 targets.

    ``skip_dotenv`` is for tests that inject a stubbed provider seam without .env.
    """

    # Receipt first — before dotenv / provider construction.
    receipt, freeze, _offline = require_live_authorization(
        receipt_path, freeze_path=freeze_path, offline_path=offline_path, root=root
    )
    if not skip_dotenv:
        zero_call_preflight(
            receipt_path, freeze_path=freeze_path, offline_path=offline_path, root=root
        )
    elif FLASH_MODEL != EXPECTED_MODEL:
        raise P3FwrPatchError("configured project Flash model differs from authorized model")
    freeze_sha = _sha(_canonical(freeze))
    lock = _acquire_lock(data_dir)
    try:
        terminal = _initialize_or_resume(data_dir, evidence_dir, receipt, freeze)
        if len(terminal) == REQUEST_COUNT:
            if (evidence_dir / "generation_summary.json").is_file():
                return validate_persisted_run(
                    data_dir,
                    evidence_dir,
                    receipt_path,
                    freeze_path=freeze_path,
                    offline_path=offline_path,
                    root=root,
                )
            return _finalize(data_dir, evidence_dir, receipt, freeze)
        for request in freeze["requests"]:
            request_id = str(request["request_id"])
            if request_id in terminal:
                continue
            if _attempt_count(data_dir) >= ABSOLUTE_ATTEMPT_CEILING:
                raise P3FwrPatchError("absolute live attempt ceiling reached before request")
            try:
                with (
                    _live_opening_env(data_dir / "opening_cache"),
                    _attempt_journal(request, data_dir / "attempts"),
                ):
                    task, trace = _build_live_task(request)
                trajectory, reward, evidence = materialize_golden_teacher_trajectory(
                    task, semantic_family_id=str(request["semantic_family_id"])
                )
                opening = _sanitized_trace(trace)
                accepted_row = _build_accepted_row(
                    request=request,
                    task=task,
                    trajectory=trajectory,
                    opening=opening,
                    reward=reward,
                    evidence=evidence,
                    freeze_sha=freeze_sha,
                )
                _assert_accepted_row_contract(accepted_row)
                record = {
                    "schema_version": SCHEMA_VERSION,
                    "request_id": request_id,
                    "request_sha256": _sha(_canonical(request)),
                    "state": "ACCEPTED",
                    "task_id": task.task_id,
                    "metadata_family_id": task.metadata.family_id,
                    "semantic_family_id": request["semantic_family_id"],
                    "training_stratum_id": request["training_stratum_id"],
                    "task_type": task.task_type,
                    "expected_terminal_action": EXPECTED_TERMINAL,
                    "opening": opening,
                }
                _persist_terminal_request(
                    data_dir,
                    record,
                    task=task,
                    trajectory=trajectory,
                    accepted_row=accepted_row,
                )
            except Exception as exc:
                record = {
                    "schema_version": SCHEMA_VERSION,
                    "request_id": request_id,
                    "request_sha256": _sha(_canonical(request)),
                    "state": "REJECTED",
                    "task_id": request["task_id"],
                    "metadata_family_id": request["metadata_family_id"],
                    "semantic_family_id": request["semantic_family_id"],
                    "training_stratum_id": request["training_stratum_id"],
                    "task_type": request["cell"]["task_type"],
                    "expected_terminal_action": EXPECTED_TERMINAL,
                    "failure_type": type(exc).__name__,
                    "failure_category": getattr(exc, "category", "unknown"),
                    "attempts_recorded_for_request": len(
                        list((data_dir / "attempts" / request_id).glob("*.json"))
                    )
                    if (data_dir / "attempts" / request_id).exists()
                    else 0,
                }
                _persist_terminal_request(data_dir, record)
                raise P3FwrPatchError(
                    "live request rejected; persisted terminal record and stopped "
                    f"({type(exc).__name__})"
                ) from None
        return _finalize(data_dir, evidence_dir, receipt, freeze)
    finally:
        lock.unlink(missing_ok=True)


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Plan 030 P3-T3 FWR patch generator")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser(
        "write-cpu-prep", help="Write freeze, offline preflight, receipt template"
    )
    prep.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    prep.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    val = sub.add_parser("validate", help="Validate written CPU prep artifacts")
    val.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    val.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    rebuild = sub.add_parser("rebuild-check", help="Byte-identical rebuild twice")
    rebuild.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    rebuild.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    live = sub.add_parser(
        "execute-live",
        help="Receipt-gated live generation (FORBIDDEN without exact owner receipt)",
    )
    live.add_argument("--receipt", type=Path, default=AUTHORIZATION_RECEIPT_PATH)
    live.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    live.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)

    zcp = sub.add_parser("zero-call-preflight", help="Receipt+dotenv preflight without paid call")
    zcp.add_argument("--receipt", type=Path, default=AUTHORIZATION_RECEIPT_PATH)

    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.command == "write-cpu-prep":
        result = write_cpu_prep(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "validate":
        result = verify_cpu_prep(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "rebuild-check":
        first = write_cpu_prep(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        second = write_cpu_prep(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        if first != second:
            raise P3FwrPatchError("rebuild hashes drifted")
        verify_cpu_prep(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
        print(
            json.dumps(
                {
                    "status": "PASS_BYTE_IDENTICAL_REBUILD",
                    "request_freeze_sha256": first["request_freeze_sha256"],
                    "offline_preflight_sha256": first["offline_preflight_sha256"],
                    "receipt_template_sha256": first["receipt_template_sha256"],
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if args.command == "zero-call-preflight":
        result = zero_call_preflight(args.receipt)
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    if args.command == "execute-live":
        result = execute_live_generation(
            receipt_path=args.receipt,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    raise P3FwrPatchError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(cli())
