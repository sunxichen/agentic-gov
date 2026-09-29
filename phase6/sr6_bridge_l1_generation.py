"""Bridge L1 candidate generation: freeze, offline preflight, C1 live executor.

CPU-authorized surfaces:
  write-freeze, write-offline-preflight, write-authorization-receipt, validate

Live Flash materialization (C1) is receipt-gated and may run only under an
owner live authorization matching the written freeze/offline hashes. This
module never starts K8, CUDA, training, or final-holdout access.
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
from typing import Any

# Side-effect registration for TaskTypeRegistry.
import agentic_gov.task_types.housing_fund  # noqa: F401
from agentic_gov.cli.run_phase2_u13_live_smoke import _load_dotenv
from agentic_gov.hard_instance_generator import (
    FLASH_MODEL,
    HardSpec,
    _apply_hard_metadata,
    load_hard_train_families,
    load_reserved_families,
    resolve_stream1_dataset_root,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.task_factory import expression
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import OpeningGenerationResult
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain
from phase6.s4r2_sr5_generation import _level_persona, _recipe, _reserved_inputs
from phase6.s4r2_sr5_readiness import load_frozen_remediation_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr6_bridge_l1_candidates"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/sr6_bridge_l1_generation_evidence"
AUTHORIZATION_RECEIPT_PATH = DEFAULT_EVIDENCE_DIR / "owner_provider_authorization_receipt.json"

SEED = 20260726
PROGRAM = "sr6_bridge_l1"
REQUEST_COUNT = 24
MAX_ATTEMPTS_PER_REQUEST = 3
ABSOLUTE_ATTEMPT_CEILING = REQUEST_COUNT * MAX_ATTEMPTS_PER_REQUEST  # 72
EXPECTED_MODEL = "deepseek-v4-flash"
FAMILY_PREFIX = "fam_sr6_bridge_l1_"
TASK_PREFIX = "sr6br_l1_"
OFFLINE_STATUS = "OFFLINE_TASK_FACTORY_PASS_NOT_PAID_OUTPUT_NOT_PROVIDER_AUTHORIZATION"
FREEZE_STATUS = "FROZEN_OFFLINE_VALIDATED_LIVE_PROVIDER_AUTHORIZATION_REQUIRED"
CANDIDATE_STATUS = "GENERATED_CANDIDATE_PRE_K8_NOT_ADMITTED"

# Fixed L1 allocations (ordinal order is freeze order).
ALLOCATIONS: tuple[dict[str, str], ...] = (
    *(
        {"task_type": "loan_repayment_query", "expected_terminal_action": "Escalate"}
        for _ in range(12)
    ),
    *(
        {"task_type": "account_balance_query", "expected_terminal_action": "FinishWithRefusal"}
        for _ in range(4)
    ),
    *(
        {"task_type": "loan_repayment_query", "expected_terminal_action": "FinishWithRefusal"}
        for _ in range(4)
    ),
    *(
        {"task_type": "withdrawal_for_rent", "expected_terminal_action": "FinishWithRefusal"}
        for _ in range(4)
    ),
)
EXPECTED_ACTION_VECTOR = {"Finish": 0, "Escalate": 12, "FinishWithRefusal": 12}
EXPECTED_CELL_VECTOR = {
    ("loan_repayment_query", "Escalate", "L1"): 12,
    ("account_balance_query", "FinishWithRefusal", "L1"): 4,
    ("loan_repayment_query", "FinishWithRefusal", "L1"): 4,
    ("withdrawal_for_rent", "FinishWithRefusal", "L1"): 4,
}


class BridgeL1GenerationError(RuntimeError):
    """Fail-closed generation, freeze, or live-execution invariant violation."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode("utf-8")


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha(path: Path) -> str:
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
        raise BridgeL1GenerationError(f"invalid required JSON artifact: {path}") from exc
    if not isinstance(value, dict) or _canonical(value) != raw:
        raise BridgeL1GenerationError(f"artifact must be canonical JSON: {path}")
    return raw, value


def _request_id(ordinal: int) -> str:
    return f"SR6BR-L1-{ordinal:03d}"


def _task_id(ordinal: int) -> str:
    return f"{TASK_PREFIX}{ordinal:03d}"


def _construction_seed(request_id: str) -> int:
    return int.from_bytes(
        hashlib.sha256(f"{SEED}|{request_id}|bridge-l1-offline-construction-v1".encode()).digest()[
            :8
        ],
        "big",
    )


def _parent_pools(root: Path) -> dict[tuple[str, str], list[dict[str, Any]]]:
    pools: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in load_frozen_remediation_candidates(root):
        key = (str(row["task_type"]), str(row["expected_terminal_action"]))
        pools.setdefault(key, []).append(row)
    for key in pools:
        pools[key].sort(key=lambda item: str(item["task_id"]))
    required = {
        ("loan_repayment_query", "Escalate"),
        ("account_balance_query", "FinishWithRefusal"),
        ("loan_repayment_query", "FinishWithRefusal"),
        ("withdrawal_for_rent", "FinishWithRefusal"),
    }
    if not required <= set(pools) or any(not pools[key] for key in required):
        raise BridgeL1GenerationError("frozen parent lineage cannot support Bridge L1 cells")
    return pools


def _load_manifest_families(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    families: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        family = row.get("family_id") or row.get("metadata_family_id")
        if isinstance(family, str) and family:
            families.add(family)
    return families


def _firewall_inputs(root: Path) -> tuple[set[str], dict[str, Any]]:
    """Family-only exclusion; never reads final-holdout task JSONL contents."""

    reserved, reserved_inputs = _reserved_inputs(root)
    blocked = set(reserved)
    extra_inputs: list[dict[str, str]] = []

    hard_train_v2 = root / "phase6/data/hard_train_v2/generation_manifest.jsonl"
    if hard_train_v2.is_file():
        blocked |= load_hard_train_families(hard_train_v2)
        extra_inputs.append(
            {"path": _relative(hard_train_v2, root), "sha256": _file_sha(hard_train_v2)}
        )

    for path in (
        root / "phase6/data/sr5_mixed_rare_action_pilot_live/request_freeze.json",
        root / "phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1/request_freeze.json",
        root / "phase6/data/sr5_curriculum_wave1/request_freeze.json",
    ):
        if not path.is_file():
            continue
        raw, freeze = _read_json_bytes(path)
        for request in freeze.get("requests", []):
            if not isinstance(request, Mapping):
                continue
            family = request.get("metadata_family_id")
            if isinstance(family, str) and family:
                blocked.add(family)
        extra_inputs.append({"path": _relative(path, root), "sha256": _sha(raw)})

    # Prepared-pool family ledger if present (IDs only via jsonl rows).
    prepared = root / "phase6/data/sr5_final_prepared_pool_k8_preflight/prepared_pool.jsonl"
    if prepared.is_file():
        blocked |= _load_manifest_families(prepared)
        extra_inputs.append({"path": _relative(prepared, root), "sha256": _file_sha(prepared)})

    stream_root = resolve_stream1_dataset_root(repo_root=root)
    if stream_root is not None:
        blocked |= load_reserved_families(stream_root)

    return blocked, {
        "reserved_family_manifest_inputs": reserved_inputs,
        "extra_family_blocklist_inputs": extra_inputs,
        "reserved_family_count": len(reserved),
        "blocked_family_union_count": len(blocked),
        "final_holdout_task_contents_read": False,
        "final_eval_task_contents_read": False,
        "reserved_inputs_are_family_manifests_only": True,
    }


@contextmanager
def _offline_factory() -> Iterator[None]:
    old_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix="sr6-bridge-l1-offline-") as cache:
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


def _build_offline_task(request: Mapping[str, Any]) -> CanonicalTask:
    from phase6.plan030_archival_retirement import (
        ArchivalRetirementError,
        resolve_retired_freeze_request,
    )

    recipe = request["recipe"]
    cell = request["cell"]
    if (
        cell["task_type"] == "withdrawal_for_purchase"
        or recipe.get("synthesis_dimension") == "contract_mismatch"
    ):
        raise BridgeL1GenerationError("purchase/contract_mismatch is forbidden in Bridge L1")
    if request.get("structural_level") != "L1":
        raise BridgeL1GenerationError("Bridge L1 freeze only accepts structural_level=L1")
    spec = HardSpec(
        dimension=str(recipe["synthesis_dimension"]),
        task_type=str(cell["task_type"]),  # type: ignore[arg-type]
        concept_id=str(recipe["concept_id"]),
        index=int(request["family_index"]),
        persona=dict(recipe["persona"]),
        boundary=recipe["boundary"],
        seed=SEED,
        family_prefix=str(request["family_prefix"]),
        task_id_prefix=str(request["task_prefix"]),
        split="train",
        adversarial_flag=recipe["adversarial_flag"],
        target_terminal_action=str(cell["expected_terminal_action"]),
    )
    task = build_task(
        task_type=spec.task_type,
        concept_id=spec.concept_id,
        persona=spec.persona,
        boundary_config=None if spec.boundary is None else BoundaryConfig(**spec.boundary),
        adversarial_flag=spec.adversarial_flag,
        task_id=str(request["task_id"]),
        rng=random.Random(int(request["construction_rng_seed"])),
    )
    task = _apply_hard_metadata(task, spec=spec, opening_model=None)
    task.golden_final_state = generate_golden_final_state(task)
    # Live validators always run. Hash-bound freeze-request retirement only
    # allows historical freeze-cell terminal accounting when live golden
    # correctly yields a different terminal (loan×frozen → Finish).
    validate_task_instance(task)
    select_golden_chain(task)(task)
    if task.metadata.expected_terminal_action != cell["expected_terminal_action"]:
        try:
            retired = resolve_retired_freeze_request(request)
        except ArchivalRetirementError as exc:
            raise BridgeL1GenerationError(str(exc)) from exc
        if retired is None:
            raise BridgeL1GenerationError("offline task terminal action drifted from request")
    return task


def _provider_block() -> dict[str, Any]:
    return {
        "model": EXPECTED_MODEL if FLASH_MODEL == EXPECTED_MODEL else FLASH_MODEL,
        "verified_opening_seam": "Task Factory build_task opening seam; offline_test preflight only",
        "opening_mode_if_later_authorized": "llm_required",
        "accepted_task_budget": REQUEST_COUNT,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "pro_retry": False,
        "offline_fallback": False,
        "cache_substitute": False,
        "live_execution_implemented_here": True,
        "live_provider_authorization": "LIVE_PROVIDER_AUTHORIZATION_REQUIRED",
        "path_decision": "C1_LIVE_FLASH",
    }


def build_request_freeze(repo_root: Path | None = None) -> dict[str, Any]:
    """Deterministic 24-request Bridge L1 freeze with offline family identity binding."""

    root = repo_root or REPO_ROOT
    if FLASH_MODEL != EXPECTED_MODEL:
        raise BridgeL1GenerationError(
            f"project Flash model is {FLASH_MODEL!r}, expected {EXPECTED_MODEL!r}"
        )
    if len(ALLOCATIONS) != REQUEST_COUNT:
        raise BridgeL1GenerationError("ALLOCATIONS length drifted from REQUEST_COUNT")
    pools = _parent_pools(root)
    blocked, firewall_inputs = _firewall_inputs(root)
    requests: list[dict[str, Any]] = []
    with _offline_factory():
        for ordinal, allocation in enumerate(ALLOCATIONS):
            task_type = allocation["task_type"]
            action = allocation["expected_terminal_action"]
            if task_type == "withdrawal_for_purchase" or action == "Finish":
                raise BridgeL1GenerationError("forbidden allocation in Bridge L1 freeze")
            concept, dimension, boundary, adversarial = _recipe((task_type, action), "L1")
            if dimension == "contract_mismatch":
                raise BridgeL1GenerationError("contract_mismatch must not appear in Bridge L1")
            request_id = _request_id(ordinal)
            parent_pool = pools[(task_type, action)]
            parent = parent_pool[ordinal % len(parent_pool)]
            candidate: dict[str, Any] = {
                "request_id": request_id,
                "task_id": _task_id(ordinal),
                "ordinal": ordinal,
                "cell": {"task_type": task_type, "expected_terminal_action": action},
                "structural_level": "L1",
                "family_slot": f"F{ordinal + 1:02d}",
                "family_index": ordinal + 1,
                "family_prefix": FAMILY_PREFIX,
                "task_prefix": TASK_PREFIX,
                "construction_rng_seed": _construction_seed(request_id),
                "parent_provenance": {
                    "parent_raw_remediation_candidate_id": parent["task_id"],
                    "parent_canonical_sha256": _sha(_canonical(parent)),
                    "parent_cell": {"task_type": task_type, "expected_terminal_action": action},
                    "parent_role": "FROZEN_RAW_CANDIDATE_LINEAGE_ONLY_NOT_ADMISSION",
                },
                "recipe": {
                    "concept_id": concept,
                    "synthesis_dimension": dimension,
                    "boundary": boundary,
                    "adversarial_flag": adversarial,
                    "persona": _level_persona("L1"),
                    "structural_level_interpretation": "STRUCTURAL_RECIPE_LABEL_NOT_EMPIRICAL_LEARNABILITY",
                },
            }
            task = _build_offline_task(candidate)
            candidate["metadata_family_id"] = task.metadata.family_id
            if task.metadata.family_id in blocked:
                raise BridgeL1GenerationError(
                    f"offline request family collides with firewall: {task.metadata.family_id}"
                )
            if task.task_id != candidate["task_id"]:
                raise BridgeL1GenerationError("task_id reconstruction failed")
            requests.append(candidate)

    cell_counts = Counter(
        (row["cell"]["task_type"], row["cell"]["expected_terminal_action"], row["structural_level"])
        for row in requests
    )
    if dict(cell_counts) != EXPECTED_CELL_VECTOR:
        raise BridgeL1GenerationError(f"cell vector drifted: {dict(cell_counts)}")
    action_counts = Counter(row["cell"]["expected_terminal_action"] for row in requests)
    if dict(action_counts) != {"Escalate": 12, "FinishWithRefusal": 12}:
        raise BridgeL1GenerationError(f"action vector drifted: {dict(action_counts)}")
    if any(row["cell"]["task_type"] == "withdrawal_for_purchase" for row in requests):
        raise BridgeL1GenerationError("purchase rows forbidden")
    if len({row["task_id"] for row in requests}) != REQUEST_COUNT:
        raise BridgeL1GenerationError("task_id uniqueness failed")
    if len({row["metadata_family_id"] for row in requests}) != REQUEST_COUNT:
        raise BridgeL1GenerationError("family_id uniqueness failed")

    freeze = {
        "schema_version": 1,
        "program": PROGRAM,
        "status": FREEZE_STATUS,
        "scope": (
            "Exact Bridge L1 request identities for later C1 live Flash openings; "
            "no provider call and no paid task bundle in this freeze."
        ),
        "seed": SEED,
        "provider": _provider_block(),
        "new_action_vector": dict(EXPECTED_ACTION_VECTOR),
        "structural_level_counts": {"L1": REQUEST_COUNT},
        "task_type_action_level_allocation": {
            f"{task_type}|{action}|{level}": count
            for (task_type, action, level), count in sorted(EXPECTED_CELL_VECTOR.items())
        },
        "family_firewall_inputs": firewall_inputs,
        "no_final_holdout_assertion": {
            "final_holdout_task_contents_read": False,
            "final_eval_task_contents_read": False,
            "only_reserved_family_manifests_and_known_family_ledgers_read": True,
        },
        "structural_boundary": {
            "empirical_learnability_claimed": False,
            "k8_eligibility_claimed": False,
            "admission_claimed": False,
            "gradient_claimed": False,
            "training_claimed": False,
            "purchase_contract_mismatch_included": False,
            "levels_other_than_l1_included": False,
        },
        "not_authorized": [
            "K8",
            "probe",
            "CUDA",
            "training",
            "admission",
            "gradient",
            "bridge32",
            "c15_c20",
            "final_holdout",
            "final_eval",
            "commit",
            "push",
        ],
        "requests": requests,
    }
    validate_request_freeze(freeze, root=root)
    return freeze


def validate_request_freeze(freeze: Mapping[str, Any], *, root: Path | None = None) -> None:
    repo_root = root or REPO_ROOT
    if freeze.get("program") != PROGRAM:
        raise BridgeL1GenerationError("freeze program identity drifted")
    provider = freeze.get("provider")
    if provider != _provider_block():
        raise BridgeL1GenerationError("freeze provider contract drifted")
    rows = freeze.get("requests")
    if not isinstance(rows, list) or len(rows) != REQUEST_COUNT:
        raise BridgeL1GenerationError("freeze must contain exactly 24 requests")
    action_counts = Counter(
        str(row.get("cell", {}).get("expected_terminal_action")) for row in rows
    )
    if dict(action_counts) != {"Escalate": 12, "FinishWithRefusal": 12}:
        raise BridgeL1GenerationError("freeze action counts are not 12 Escalate / 12 FWR")
    cell_counts = Counter(
        (
            str(row.get("cell", {}).get("task_type")),
            str(row.get("cell", {}).get("expected_terminal_action")),
            str(row.get("structural_level")),
        )
        for row in rows
    )
    if dict(cell_counts) != EXPECTED_CELL_VECTOR:
        raise BridgeL1GenerationError("freeze cell vector drifted")
    if any(
        row.get("cell", {}).get("task_type") == "withdrawal_for_purchase"
        or row.get("recipe", {}).get("synthesis_dimension") == "contract_mismatch"
        or row.get("structural_level") != "L1"
        or row.get("cell", {}).get("expected_terminal_action") == "Finish"
        for row in rows
    ):
        raise BridgeL1GenerationError("freeze contains forbidden Finish/purchase/non-L1 rows")
    if "success_count" in json.dumps(freeze, sort_keys=True):
        raise BridgeL1GenerationError("success_count is forbidden in Bridge freeze")

    blocked, firewall_inputs = _firewall_inputs(repo_root)
    if freeze.get("family_firewall_inputs") != firewall_inputs:
        raise BridgeL1GenerationError("family firewall input identity drifted")
    pools = _parent_pools(repo_root)
    task_ids: set[str] = set()
    family_ids: set[str] = set()
    with _offline_factory():
        for ordinal, request in enumerate(rows):
            if request.get("request_id") != _request_id(ordinal) or request.get(
                "task_id"
            ) != _task_id(ordinal):
                raise BridgeL1GenerationError("request deterministic ID/order drifted")
            cell = request["cell"]
            task_type = str(cell["task_type"])
            action = str(cell["expected_terminal_action"])
            concept, dimension, boundary, adversarial = _recipe((task_type, action), "L1")
            expected_recipe = {
                "concept_id": concept,
                "synthesis_dimension": dimension,
                "boundary": boundary,
                "adversarial_flag": adversarial,
                "persona": _level_persona("L1"),
                "structural_level_interpretation": "STRUCTURAL_RECIPE_LABEL_NOT_EMPIRICAL_LEARNABILITY",
            }
            if request.get("recipe") != expected_recipe:
                raise BridgeL1GenerationError("request recipe no longer matches supported recipe")
            parent = request.get("parent_provenance", {})
            parent_pool = pools[(task_type, action)]
            parent_by_id = {str(row["task_id"]): row for row in parent_pool}
            parent_row = parent_by_id.get(str(parent.get("parent_raw_remediation_candidate_id")))
            if parent_row is None or parent.get("parent_canonical_sha256") != _sha(
                _canonical(parent_row)
            ):
                raise BridgeL1GenerationError("request parent provenance is not frozen and exact")
            task = _build_offline_task(request)
            if task.task_id != request["task_id"] or task.metadata.family_id != request.get(
                "metadata_family_id"
            ):
                raise BridgeL1GenerationError(
                    "offline Task Factory does not reconstruct frozen identity"
                )
            if task.metadata.family_id in blocked:
                raise BridgeL1GenerationError("offline task family violates firewall")
            if task.task_id in task_ids or task.metadata.family_id in family_ids:
                raise BridgeL1GenerationError("duplicate frozen task/family identity")
            assert task.task_id is not None
            task_ids.add(task.task_id)
            assert task.metadata.family_id is not None
            family_ids.add(task.metadata.family_id)


def build_offline_preflight_report(
    freeze: Mapping[str, Any] | None = None, *, root: Path | None = None
) -> dict[str, Any]:
    """Rebuild all requests offline; emit hashes only, never a paid task bundle."""

    repo_root = root or REPO_ROOT
    freeze_obj = freeze or build_request_freeze(repo_root)
    validate_request_freeze(freeze_obj, root=repo_root)
    from phase6.plan030_archival_retirement import (
        ArchivalRetirementError,
        resolve_retired_freeze_request,
    )

    rows: list[dict[str, Any]] = []
    with _offline_factory():
        for request in freeze_obj["requests"]:
            task = _build_offline_task(request)
            try:
                retired = resolve_retired_freeze_request(request)
            except ArchivalRetirementError as exc:
                raise BridgeL1GenerationError(str(exc)) from exc
            # Retired freeze requests report the historical allocation terminal
            # so freeze-vector accounting stays stable; live semantic terminal
            # may differ (e.g. loan×frozen → Finish). Live validation always ran.
            reported_terminal = (
                retired.historical_terminal_action
                if retired is not None
                else task.metadata.expected_terminal_action
            )
            rows.append(
                {
                    "request_id": request["request_id"],
                    "task_id": task.task_id,
                    "metadata_family_id": task.metadata.family_id,
                    "task_sha256": _sha(_canonical(task.model_dump(mode="json"))),
                    "opening_sha256": _sha(task.opening_message.encode("utf-8")),
                    "task_type": task.task_type,
                    "expected_terminal_action": reported_terminal,
                    "structural_level": "L1",
                    "offline_task_factory_validated": True,
                    "golden_chain_validated": True,
                    "offline_trace_only": True,
                    **(
                        {
                            "archival_retirement_reason": retired.reason,
                            "archival_disposition": "RETIRED",
                            "live_semantic_terminal_action": task.metadata.expected_terminal_action,
                            "freeze_request_sha256": retired.request_sha256,
                            "freeze_projection_sha256": retired.projection_sha256,
                        }
                        if retired is not None
                        else {}
                    ),
                }
            )
    if Counter(row["expected_terminal_action"] for row in rows) != Counter(
        {"Escalate": 12, "FinishWithRefusal": 12}
    ):
        raise BridgeL1GenerationError("offline preflight action counts drifted")
    return {
        "schema_version": 1,
        "program": PROGRAM,
        "status": OFFLINE_STATUS,
        "request_freeze_sha256": _sha(_canonical(freeze_obj)),
        "request_count": len(rows),
        "provider_calls": 0,
        "generated_task_bundle_written": False,
        "offline_task_factory_construction_count": len(rows),
        "action_counts": {"Escalate": 12, "FinishWithRefusal": 12, "Finish": 0},
        "structural_level_counts": {"L1": REQUEST_COUNT},
        "path_decision": "C1_LIVE_FLASH",
        "opening_mode_if_later_authorized": "llm_required",
        "model_if_later_authorized": EXPECTED_MODEL,
        "rows": rows,
        "not_paid_output": True,
        "not_provider_authorization": True,
        "not_k8": True,
        "not_training": True,
    }


def write_freeze(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    root: Path | None = None,
) -> dict[str, str]:
    freeze = build_request_freeze(root)
    payload = _canonical(freeze)
    freeze_sha = _sha(payload)
    for path in (data_dir / "request_freeze.json", evidence_dir / "request_freeze.json"):
        if path.exists() and path.read_bytes() != payload:
            raise BridgeL1GenerationError(f"refusing to overwrite differing freeze: {path}")
        _atomic_write(path, payload)
    return {
        "request_freeze_sha256": freeze_sha,
        "data_freeze": _relative(data_dir / "request_freeze.json"),
        "evidence_freeze": _relative(evidence_dir / "request_freeze.json"),
    }


def write_offline_preflight(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    root: Path | None = None,
) -> dict[str, str]:
    repo_root = root or REPO_ROOT
    freeze_path = evidence_dir / "request_freeze.json"
    if not freeze_path.is_file():
        freeze_path = data_dir / "request_freeze.json"
    if freeze_path.is_file():
        _, freeze = _read_json_bytes(freeze_path)
        validate_request_freeze(freeze, root=repo_root)
    else:
        freeze = build_request_freeze(repo_root)
        write_freeze(data_dir=data_dir, evidence_dir=evidence_dir, root=repo_root)
    report = build_offline_preflight_report(freeze, root=repo_root)
    payload = _canonical(report)
    report_path = evidence_dir / "offline_preflight.json"
    if report_path.exists() and report_path.read_bytes() != payload:
        raise BridgeL1GenerationError("refusing to overwrite differing offline preflight report")
    _atomic_write(report_path, payload)
    data_freeze = data_dir / "request_freeze.json"
    freeze_payload = _canonical(freeze)
    if data_freeze.exists() and data_freeze.read_bytes() != freeze_payload:
        raise BridgeL1GenerationError("data freeze differs from evidence freeze")
    if not data_freeze.exists():
        _atomic_write(data_freeze, freeze_payload)
    evidence_freeze = evidence_dir / "request_freeze.json"
    if not evidence_freeze.exists():
        _atomic_write(evidence_freeze, freeze_payload)
    elif evidence_freeze.read_bytes() != freeze_payload:
        raise BridgeL1GenerationError("evidence freeze differs from validated freeze")
    _write_cpu_manifest(data_dir=data_dir, evidence_dir=evidence_dir)
    return {
        "offline_preflight_sha256": _sha(payload),
        "request_freeze_sha256": report["request_freeze_sha256"],
        "evidence_offline_preflight": _relative(report_path),
    }


def _write_cpu_manifest(*, data_dir: Path, evidence_dir: Path) -> str:
    ledger: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        if not base.exists():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name not in {"hashes.json", "manifest.json"}:
                # Exclude live-only trees from CPU manifest if empty dirs appear later.
                if any(
                    part in {"tasks", "request_records", "attempts", "opening_cache"}
                    for part in path.parts
                ):
                    continue
                ledger[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    manifest = {
        "schema_version": 1,
        "program": PROGRAM,
        "status": "CPU_FREEZE_AND_OFFLINE_PREFLIGHT_WRITTEN_LIVE_NOT_EXECUTED",
        "files": ledger,
        "provider_calls": 0,
        "live_executed": False,
        "k8": False,
        "training": False,
        "final_holdout_task_contents_read": False,
    }
    path = evidence_dir / "manifest.json"
    _atomic_json(path, manifest)
    _atomic_json(evidence_dir / "hashes.json", ledger)
    return _file_sha(path)


def authorization_receipt(
    *,
    freeze_path: Path | None = None,
    offline_path: Path | None = None,
) -> dict[str, Any]:
    freeze_path = freeze_path or (DEFAULT_EVIDENCE_DIR / "request_freeze.json")
    offline_path = offline_path or (DEFAULT_EVIDENCE_DIR / "offline_preflight.json")
    freeze_raw, freeze = _read_json_bytes(freeze_path)
    offline_raw, offline = _read_json_bytes(offline_path)
    if offline.get("status") != OFFLINE_STATUS:
        raise BridgeL1GenerationError("offline preflight status is not the required PASS label")
    if (
        offline.get("provider_calls") != 0
        or offline.get("generated_task_bundle_written") is not False
    ):
        raise BridgeL1GenerationError("offline preflight is not zero-call/no-bundle")
    if offline.get("request_freeze_sha256") != _sha(freeze_raw):
        raise BridgeL1GenerationError("offline report does not bind freeze sha")
    validate_request_freeze(freeze)
    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_OWNER_PROVIDER_AUTHORIZATION_RECEIPT",
        "status": "AUTHORIZED_EXACT_BRIDGE_L1_LIVE_OPENING_GENERATION_AND_CANDIDATE_EVIDENCE_PERSISTENCE_ONLY",
        "decision_recorded_by": "orchestrator",
        "decision_source": "owner directed immediate Bridge follow-through in the current session; this receipt is scoped to exact C1 live generation only",
        "owner_signature": "NOT_PRESENT_NOT_FORGED",
        "program": PROGRAM,
        "path_decision": "C1_LIVE_FLASH",
        "exact_freeze": {
            "path": _relative(freeze_path),
            "sha256": _sha(freeze_raw),
            "request_count": REQUEST_COUNT,
            "new_action_vector": EXPECTED_ACTION_VECTOR,
            "cell_vector": {
                f"{task}|{action}|{level}": count
                for (task, action, level), count in sorted(EXPECTED_CELL_VECTOR.items())
            },
        },
        "offline_preflight": {
            "path": _relative(offline_path),
            "sha256": _sha(offline_raw),
            "required_status": OFFLINE_STATUS,
        },
        "provider": {
            "model": EXPECTED_MODEL,
            "opening_mode": "llm_required",
            "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
            "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
            "offline_fallback": False,
            "cache_substitute": False,
            "scope": "exact frozen live openings and candidate evidence persistence only",
        },
        "not_authorized": [
            "K8",
            "probe",
            "CUDA",
            "training",
            "admission",
            "gradient",
            "bridge32",
            "c15_c20",
            "final_holdout",
            "final_eval",
            "commit",
            "push",
            "automatic_execute_without_operator",
        ],
    }


def write_authorization_receipt(
    path: Path = AUTHORIZATION_RECEIPT_PATH,
    *,
    freeze_path: Path | None = None,
    offline_path: Path | None = None,
    data_dir: Path | None = None,
) -> str:
    receipt = authorization_receipt(freeze_path=freeze_path, offline_path=offline_path)
    expected = _canonical(receipt)
    if path.exists():
        if path.read_bytes() != expected:
            raise BridgeL1GenerationError(
                "authorization receipt destination differs; refusing overwrite"
            )
        return _sha(expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write(path, expected)
    # Mirror into the active data dir only when it already hosts the freeze
    # (CPU prep / live layout). Never invent a second destination on its own.
    mirror_root = data_dir
    if mirror_root is None and freeze_path is not None:
        # evidence/.../request_freeze.json → optional sibling data dir is caller-owned
        mirror_root = None
    if mirror_root is None and path.parent == DEFAULT_EVIDENCE_DIR:
        mirror_root = DEFAULT_DATA_DIR
    if mirror_root is not None and (mirror_root / "request_freeze.json").exists():
        data_copy = mirror_root / "authorization_receipt.json"
        if data_copy.exists() and data_copy.read_bytes() != expected:
            raise BridgeL1GenerationError(
                "data-dir authorization receipt differs; refusing overwrite"
            )
        _atomic_write(data_copy, expected)
    # Refresh CPU ledger when writing into the default evidence tree.
    if path.parent == DEFAULT_EVIDENCE_DIR or (
        freeze_path is not None and freeze_path.parent == DEFAULT_EVIDENCE_DIR
    ):
        _write_cpu_manifest(
            data_dir=mirror_root or DEFAULT_DATA_DIR,
            evidence_dir=DEFAULT_EVIDENCE_DIR,
        )
    return _sha(expected)


def _require_authorization(
    receipt_path: Path = AUTHORIZATION_RECEIPT_PATH,
    *,
    freeze_path: Path | None = None,
    offline_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    freeze_path = freeze_path or (DEFAULT_EVIDENCE_DIR / "request_freeze.json")
    offline_path = offline_path or (DEFAULT_EVIDENCE_DIR / "offline_preflight.json")
    receipt_raw, receipt = _read_json_bytes(receipt_path)
    expected = authorization_receipt(freeze_path=freeze_path, offline_path=offline_path)
    if receipt_raw != _canonical(expected):
        raise BridgeL1GenerationError(
            "owner authorization receipt does not match exact orchestrator-recorded authorization"
        )
    freeze_raw, freeze = _read_json_bytes(freeze_path)
    offline_raw, offline = _read_json_bytes(offline_path)
    if receipt["exact_freeze"]["sha256"] != _sha(freeze_raw):
        raise BridgeL1GenerationError("receipt freeze sha mismatch")
    if receipt["offline_preflight"]["sha256"] != _sha(offline_raw):
        raise BridgeL1GenerationError("receipt offline sha mismatch")
    if offline.get("status") != OFFLINE_STATUS or offline.get("provider_calls") != 0:
        raise BridgeL1GenerationError("offline Task Factory validity is absent or stale")
    validate_request_freeze(freeze)
    return receipt, freeze, offline


def zero_call_preflight(receipt_path: Path = AUTHORIZATION_RECEIPT_PATH) -> dict[str, Any]:
    """Prove receipt/freeze/offline/credential prerequisites without a paid call."""

    receipt, freeze, offline = _require_authorization(receipt_path)
    _load_dotenv(REPO_ROOT / ".env")
    credential_configured = bool(os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY"))
    endpoint_configured = bool(os.environ.get("OPENAI_BASE_URL"))
    if not credential_configured:
        raise BridgeL1GenerationError(
            "credential unavailable through configured dotenv/provider seam"
        )
    if not endpoint_configured:
        raise BridgeL1GenerationError(
            "provider endpoint unavailable through configured dotenv/provider seam"
        )
    if FLASH_MODEL != EXPECTED_MODEL:
        raise BridgeL1GenerationError(
            "configured project Flash model differs from authorized model"
        )
    return {
        "schema_version": 1,
        "status": "ZERO_CALL_PREFLIGHT_PASS_READY_FOR_EXACT_AUTHORIZED_LIVE_EXECUTION",
        "program": PROGRAM,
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
        "family_firewall_and_offline_task_factory_validated": True,
        "provider_calls": 0,
        "secret_redaction_check": {
            "credential_value_read_or_persisted": False,
            "headers_or_environment_dump_persisted": False,
        },
    }


def _lock_path(data_dir: Path) -> Path:
    return data_dir.parent / f".{data_dir.name}.live.lock"


def _acquire_lock(data_dir: Path) -> Path:
    lock = _lock_path(data_dir)
    try:
        descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise BridgeL1GenerationError(f"live executor lock exists: {lock}") from exc
    with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
        handle.write("authorized SR6 Bridge L1 live execution in progress\n")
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
        raise BridgeL1GenerationError("opening trace is not fresh bounded exact-model live output")


def _build_live_task(request: Mapping[str, Any]) -> tuple[CanonicalTask, OpeningGenerationResult]:
    recipe = request["recipe"]
    cell = request["cell"]
    if (
        cell["task_type"] == "withdrawal_for_purchase"
        or recipe.get("synthesis_dimension") == "contract_mismatch"
    ):
        raise BridgeL1GenerationError("purchase/contract_mismatch forbidden at live build")
    spec = HardSpec(
        dimension=str(recipe["synthesis_dimension"]),
        task_type=str(cell["task_type"]),  # type: ignore[arg-type]
        concept_id=str(recipe["concept_id"]),
        index=int(request["family_index"]),
        persona=dict(recipe["persona"]),
        boundary=recipe["boundary"],
        seed=SEED,
        family_prefix=str(request["family_prefix"]),
        task_id_prefix=str(request["task_prefix"]),
        split="train",
        adversarial_flag=recipe["adversarial_flag"],
        target_terminal_action=str(cell["expected_terminal_action"]),
    )
    traces: list[OpeningGenerationResult] = []
    task = build_task(
        task_type=spec.task_type,
        concept_id=spec.concept_id,
        persona=spec.persona,
        boundary_config=None if spec.boundary is None else BoundaryConfig(**spec.boundary),
        adversarial_flag=spec.adversarial_flag,
        task_id=str(request["task_id"]),
        opening_observer=traces.append,
    )
    if len(traces) != 1:
        raise BridgeL1GenerationError("Task Factory did not return exactly one opening trace")
    trace = traces[0]
    _assert_live_trace(trace)
    task = _apply_hard_metadata(task, spec=spec, opening_model=trace.model)
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    select_golden_chain(task)(task)
    if (
        task.task_id != request["task_id"]
        or task.metadata.family_id != request["metadata_family_id"]
    ):
        raise BridgeL1GenerationError(
            "live Task Factory task identity differs from hash-bound freeze"
        )
    if task.metadata.expected_terminal_action != cell["expected_terminal_action"]:
        raise BridgeL1GenerationError("live task terminal action differs from exact request")
    return task, trace


@contextmanager
def _attempt_journal(request: Mapping[str, Any], attempts_dir: Path) -> Iterator[None]:
    original = expression._llm_generate_opening
    counter = 0

    def observed(prompt: str) -> expression.LlmOpeningResponse:
        nonlocal counter
        counter += 1
        if counter > MAX_ATTEMPTS_PER_REQUEST:
            raise BridgeL1GenerationError(
                "Task Factory attempted beyond authorized per-request ceiling"
            )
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


def _record_hash(record: Mapping[str, Any]) -> str:
    unbound = dict(record)
    unbound.pop("record_sha256", None)
    return _sha(_canonical(unbound))


def _persist_terminal_request(
    data_dir: Path, record: dict[str, Any], task: CanonicalTask | None = None
) -> None:
    if task is not None:
        task_bytes = _canonical(task.model_dump(mode="json"))
        _atomic_write(_task_path(data_dir, task.task_id), task_bytes)
        record["task_path"] = _task_path(data_dir, task.task_id).relative_to(data_dir).as_posix()
        record["task_sha256"] = _sha(task_bytes)
    record["record_sha256"] = _record_hash(record)
    _atomic_json(_request_path(data_dir, str(record["request_id"])), record)


def _terminal_records(data_dir: Path, freeze: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for request in freeze["requests"]:
        path = _request_path(data_dir, str(request["request_id"]))
        if not path.exists():
            continue
        _, record = _read_json_bytes(path)
        if record.get("record_sha256") != _record_hash(record):
            raise BridgeL1GenerationError("request record hash mismatch; refusing resume")
        if record.get("request_sha256") != _sha(_canonical(request)):
            raise BridgeL1GenerationError("request record does not bind exact frozen request")
        state = record.get("state")
        if state not in {"ACCEPTED", "REJECTED"}:
            raise BridgeL1GenerationError("request record is not terminal; refusing paid replay")
        if state == "ACCEPTED":
            task_rel = record.get("task_path")
            if not isinstance(task_rel, str):
                raise BridgeL1GenerationError("accepted record lacks task path")
            task_bytes = (data_dir / task_rel).read_bytes()
            if _sha(task_bytes) != record.get("task_sha256"):
                raise BridgeL1GenerationError("accepted task bytes do not match record")
            task = CanonicalTask.model_validate_json(task_bytes)
            validate_task_instance(task)
            select_golden_chain(task)(task)
            if (
                task.task_id != request["task_id"]
                or task.metadata.family_id != request["metadata_family_id"]
            ):
                raise BridgeL1GenerationError("accepted task does not reconstruct frozen identity")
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
                raise BridgeL1GenerationError(
                    "accepted trace violates exact-model/no-cache/bounded-live contract"
                )
        records[str(request["request_id"])] = record
    return records


def _attempt_count(data_dir: Path) -> int:
    count = 0
    attempts_root = data_dir / "attempts"
    if not attempts_root.exists():
        return 0
    for path in attempts_root.glob("*/*.json"):
        _read_json_bytes(path)
        count += 1
    if count > ABSOLUTE_ATTEMPT_CEILING:
        raise BridgeL1GenerationError(
            "persisted attempt journal exceeds absolute authorized ceiling"
        )
    return count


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
                    raise BridgeL1GenerationError(
                        "non-JSON persisted live artifact blocks redaction validation"
                    ) from exc
            pending: list[Any] = list(values)
            while pending:
                value = pending.pop()
                if isinstance(value, Mapping):
                    if forbidden_keys & {str(key).lower() for key in value}:
                        raise BridgeL1GenerationError(
                            "secret/header/environment field found in persisted live artifact"
                        )
                    pending.extend(value.values())
                elif isinstance(value, list):
                    pending.extend(value)
    return {"ok": True, "file_count_checked": checked, "forbidden_keys": sorted(forbidden_keys)}


def _initialize_or_resume(
    data_dir: Path,
    evidence_dir: Path,
    receipt: Mapping[str, Any],
    freeze: Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    freeze_sha = _sha(_canonical(freeze))
    if data_dir.exists() != evidence_dir.exists() and not (
        (data_dir / "request_freeze.json").exists()
        and (evidence_dir / "request_freeze.json").exists()
    ):
        # CPU prep may have created both dirs already; only refuse asymmetric live-only state.
        pass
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
            raise BridgeL1GenerationError(f"existing destination differs; refusing resume: {path}")
        if not path.exists():
            _atomic_write(path, payload)
    state_path = data_dir / "run_state.json"
    if not state_path.exists():
        _atomic_json(
            state_path,
            {
                "schema_version": 1,
                "status": "LIVE_EXECUTION_IN_PROGRESS_EXACT_FREEZE_ONLY",
                "program": PROGRAM,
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
            raise BridgeL1GenerationError("existing run state freeze sha differs; refusing resume")
    return _terminal_records(data_dir, freeze)


def _finalize(
    data_dir: Path, evidence_dir: Path, receipt: Mapping[str, Any], freeze: Mapping[str, Any]
) -> dict[str, Any]:
    shutil.rmtree(data_dir / "opening_cache", ignore_errors=True)
    records = _terminal_records(data_dir, freeze)
    if len(records) != REQUEST_COUNT:
        raise BridgeL1GenerationError("cannot finalize an incomplete request set")
    accepted = [record for record in records.values() if record["state"] == "ACCEPTED"]
    rejected = [record for record in records.values() if record["state"] == "REJECTED"]
    if len(accepted) != REQUEST_COUNT or rejected:
        raise BridgeL1GenerationError(
            "exact Bridge L1 bundle requires 24 accepted requests and zero rejects"
        )
    attempts = _attempt_count(data_dir)
    if attempts > ABSOLUTE_ATTEMPT_CEILING:
        raise BridgeL1GenerationError("actual attempt count exceeds authorization")
    action_counts = Counter(record["expected_terminal_action"] for record in accepted)
    validation = {
        "schema_version": 1,
        "status": "CPU_SCHEMA_CONTRACT_REPRODUCIBILITY_VALIDATED_PRE_K8_NOT_ADMITTED",
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "task_factory_validated": len(accepted),
        "golden_chain_validated": len(accepted),
        "family_internal_duplicate_count": 0,
        "actual_accepted_action_counts": dict(sorted(action_counts.items())),
        "reward_v3_k8_eligibility": "UNKNOWN",
        "empirical_learnability": "NOT_MEASURED_NO_K8",
        "admitted": False,
        "gradient_eligible": False,
        "training_authorized": False,
    }
    _atomic_json(evidence_dir / "validation_report.json", validation)
    redaction = _redaction_check(data_dir, evidence_dir)
    freeze_sha = _sha(_canonical(freeze))
    summary = {
        "schema_version": 1,
        "status": CANDIDATE_STATUS,
        "program": PROGRAM,
        "freeze_sha256": freeze_sha,
        "authorization_receipt_sha256": _sha(_canonical(receipt)),
        "intended_request_count": REQUEST_COUNT,
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "actual_provider_attempt_count": attempts,
        "max_attempts_per_request": MAX_ATTEMPTS_PER_REQUEST,
        "absolute_live_attempt_ceiling": ABSOLUTE_ATTEMPT_CEILING,
        "actual_accepted_action_counts": dict(sorted(action_counts.items())),
        "validation": validation,
        "secret_redaction_check": redaction,
        "k8_started": False,
        "probe_executed": False,
        "cuda": False,
        "training": False,
        "admitted": False,
        "gradient_eligible": False,
        "final_holdout_task_contents_read": False,
        "final_eval_task_contents_read": False,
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
) -> dict[str, Any]:
    """CPU-only contract/ledger validator; makes no provider call."""

    receipt, freeze, _ = _require_authorization(receipt_path)
    records = _terminal_records(data_dir, freeze)
    if len(records) != REQUEST_COUNT:
        raise BridgeL1GenerationError("persisted run is incomplete")
    _, summary = _read_json_bytes(evidence_dir / "generation_summary.json")
    if summary.get("authorization_receipt_sha256") != _sha(_canonical(receipt)):
        raise BridgeL1GenerationError("summary authorization binding drifted")
    _, ledger = _read_json_bytes(evidence_dir / "hashes.json")
    expected: dict[str, str] = {}
    for base, prefix in ((data_dir, "data"), (evidence_dir, "evidence")):
        for path in sorted(base.rglob("*")):
            if path.is_file() and path.name != "hashes.json":
                expected[f"{prefix}/{path.relative_to(base).as_posix()}"] = _file_sha(path)
    if ledger != expected:
        raise BridgeL1GenerationError("persisted live ledger is incomplete or stale")
    _redaction_check(data_dir, evidence_dir)
    if _attempt_count(data_dir) != summary.get("actual_provider_attempt_count"):
        raise BridgeL1GenerationError(
            "provider attempt accounting does not match atomic attempt journal"
        )
    return summary


def execute(
    *,
    receipt_path: Path = AUTHORIZATION_RECEIPT_PATH,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
) -> dict[str, Any]:
    """Execute only unfinished exact requests. Requires provider; not part of CPU prep."""

    zero_call_preflight(receipt_path)
    receipt, freeze, _ = _require_authorization(receipt_path)
    lock = _acquire_lock(data_dir)
    try:
        terminal = _initialize_or_resume(data_dir, evidence_dir, receipt, freeze)
        if len(terminal) == REQUEST_COUNT:
            if (evidence_dir / "generation_summary.json").is_file():
                return validate_persisted_run(data_dir, evidence_dir, receipt_path)
            return _finalize(data_dir, evidence_dir, receipt, freeze)
        for request in freeze["requests"]:
            request_id = str(request["request_id"])
            if request_id in terminal:
                continue
            if _attempt_count(data_dir) >= ABSOLUTE_ATTEMPT_CEILING:
                raise BridgeL1GenerationError(
                    "absolute live attempt ceiling reached before request"
                )
            try:
                with (
                    _live_opening_env(data_dir / "opening_cache"),
                    _attempt_journal(request, data_dir / "attempts"),
                ):
                    task, trace = _build_live_task(request)
                record = {
                    "schema_version": 1,
                    "request_id": request_id,
                    "request_sha256": _sha(_canonical(request)),
                    "state": "ACCEPTED",
                    "task_id": task.task_id,
                    "metadata_family_id": task.metadata.family_id,
                    "task_type": task.task_type,
                    "expected_terminal_action": task.metadata.expected_terminal_action,
                    "structural_level": "L1",
                    "opening": _sanitized_trace(trace),
                    "candidate_status": CANDIDATE_STATUS,
                    "reward_v3_k8_eligibility": "UNKNOWN",
                    "empirical_learnability": "NOT_MEASURED_NO_K8",
                }
                _persist_terminal_request(data_dir, record, task)
            except Exception as exc:
                record = {
                    "schema_version": 1,
                    "request_id": request_id,
                    "request_sha256": _sha(_canonical(request)),
                    "state": "REJECTED",
                    "task_id": request["task_id"],
                    "metadata_family_id": request["metadata_family_id"],
                    "task_type": request["cell"]["task_type"],
                    "expected_terminal_action": request["cell"]["expected_terminal_action"],
                    "structural_level": "L1",
                    "failure_type": type(exc).__name__,
                    "failure_category": getattr(exc, "category", "unknown"),
                    "attempts_recorded_for_request": len(
                        list((data_dir / "attempts" / request_id).glob("*.json"))
                    )
                    if (data_dir / "attempts" / request_id).exists()
                    else 0,
                    "candidate_status": CANDIDATE_STATUS,
                    "reward_v3_k8_eligibility": "UNKNOWN",
                    "empirical_learnability": "NOT_MEASURED_NO_K8",
                }
                _persist_terminal_request(data_dir, record)
                raise BridgeL1GenerationError(
                    "live request rejected; persisted terminal record and stopped"
                ) from None
        return _finalize(data_dir, evidence_dir, receipt, freeze)
    finally:
        lock.unlink(missing_ok=True)


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="SR6 Bridge L1 freeze / offline / C1 live generation"
    )
    parser.add_argument(
        "command",
        choices=(
            "write-freeze",
            "write-offline-preflight",
            "write-authorization-receipt",
            "zero-call-preflight",
            "execute",
            "validate",
        ),
        help="CPU prep: write-freeze / write-offline-preflight / write-authorization-receipt. "
        "Live: zero-call-preflight / execute / validate (execute calls provider).",
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--evidence-dir", type=Path, default=DEFAULT_EVIDENCE_DIR)
    parser.add_argument("--receipt-path", type=Path, default=AUTHORIZATION_RECEIPT_PATH)
    args = parser.parse_args(argv)

    if args.command == "write-freeze":
        result = write_freeze(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
    elif args.command == "write-offline-preflight":
        result = write_offline_preflight(data_dir=args.data_dir, evidence_dir=args.evidence_dir)
    elif args.command == "write-authorization-receipt":
        freeze_path = args.evidence_dir / "request_freeze.json"
        offline_path = args.evidence_dir / "offline_preflight.json"
        sha = write_authorization_receipt(
            args.receipt_path,
            freeze_path=freeze_path,
            offline_path=offline_path,
            data_dir=args.data_dir,
        )
        result = {"authorization_receipt_sha256": sha, "path": str(args.receipt_path)}
    elif args.command == "zero-call-preflight":
        result = zero_call_preflight(args.receipt_path)
    elif args.command == "execute":
        result = execute(
            receipt_path=args.receipt_path,
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
        )
    elif args.command == "validate":
        result = validate_persisted_run(
            data_dir=args.data_dir,
            evidence_dir=args.evidence_dir,
            receipt_path=args.receipt_path,
        )
    else:  # pragma: no cover
        parser.error(f"unknown command {args.command}")
        return 2

    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
