"""Offline preflight and live-provider authorization seam for the purchase-FWR redesign.

This module deliberately materializes review inputs only.  It never initializes a
provider, writes a candidate bundle, or treats its disposable offline openings as
paid output.
"""

from __future__ import annotations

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

from agentic_gov.hard_instance_generator import (
    _STANDARD_PERSONA,
    FLASH_MODEL,
    HardSpec,
    _apply_hard_metadata,
    assert_family_disjoint,
)
from agentic_gov.reward.aggregate import compute_reward
from agentic_gov.reward.config import frozen_v2_bundle_sha256
from agentic_gov.reward.schemas import RewardConfig
from agentic_gov.reward.v3_config_binding import V3_REWARD_FORMULA_VERSION, build_v3_config_binding
from agentic_gov.runtime.episode_runner import EpisodeResult
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantAction, AssistantTurn, Trajectory, UserTurn
from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_task, validate_task_instance
from agentic_gov.task_factory.expression import OpeningGenerationError, OpeningGenerationResult
from agentic_gov.task_factory.golden import generate_golden_final_state, select_golden_chain
from agentic_gov.task_types import TaskTypeRegistry
from agentic_gov.verifier.nli import NliHit, ThresholdedHypothesis, load_frozen_bundle
from phase6.s4r2_sr5_generation import _reserved_inputs
from phase6.s4r2_sr5_readiness import load_frozen_remediation_candidates

REPO_ROOT = Path(__file__).resolve().parents[1]
SEED = 20260723
TASK_PREFIX = "sr5pfr_"
FAMILY_PREFIX = "fam_sr5_purchase_fwr_redesign_"
LEVELS = ("L1", "L2")
SLOTS = tuple(f"F{number:02d}" for number in range(1, 9))
EXPECTED_CONFIG_SHA = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
REWARD_BINDING_ID = "sr5-purchase-fwr-redesign-v3-sr5a-20260723-r1"
FREEZE_PATH = Path("/tmp/agentic-gov-purchase-fwr-redesign-request-freeze.json")
REPORT_PATH = Path("/tmp/agentic-gov-purchase-fwr-redesign-preflight-report.json")
HASHES_PATH = Path("/tmp/agentic-gov-purchase-fwr-redesign-preflight-hashes.json")


class PurchaseFwrRedesignError(RuntimeError):
    """A fail-closed preflight or authorization error."""


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _file_sha(path: Path) -> str:
    return _sha(path.read_bytes())


def _rng_seed(request_id: str, search_index: int) -> int:
    payload = f"{SEED}|{request_id}|{search_index}|task-construction-v1".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _task_id(level: str, slot: str, search_index: int) -> str:
    return f"{TASK_PREFIX}{level.lower()}_{slot.lower()}_s{search_index:05d}"


def _persona() -> dict[str, Any]:
    return dict(_STANDARD_PERSONA)


def _required_profile(level: str) -> dict[str, Any]:
    if level == "L1":
        omitted: list[str] = []
    elif level == "L2":
        omitted = ["case_context.contract_number"]
    else:
        raise PurchaseFwrRedesignError(f"unsupported level: {level}")
    reveal = {
        "user_profile.id_number": "reveal_in_opening",
        "case_context.requested_amount": "reveal_in_opening",
        "case_context.contract_number": (
            "reveal_when_requested" if level == "L2" else "reveal_in_opening"
        ),
    }
    return {"omit_slots": omitted, "late_reveal_fields": [], "required_reveal_policy": reveal}


@contextmanager
def _offline_factory() -> Iterator[None]:
    """Force a new disposable offline cache; no provider path can be selected."""
    old_mode = os.environ.get("AGENTIC_GOV_OPENING_MODE")
    old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
    with tempfile.TemporaryDirectory(prefix="sr5-purchase-fwr-preflight-") as cache:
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


def _build_offline(request: Mapping[str, Any]) -> CanonicalTask:
    search = request["task_id_search"]
    task = build_task(
        task_type="withdrawal_for_purchase",
        concept_id="DC-22",
        persona=_persona(),
        boundary_config=BoundaryConfig(id="BD-C1", side="not_filed"),
        task_id=str(request["task_id"]),
        rng=random.Random(int(search["construction_rng_seed"])),
    )
    spec = HardSpec(
        dimension="contract_mismatch",
        task_type="withdrawal_for_purchase",
        concept_id="DC-22",
        index=int(request["ordinal"]),
        persona=_persona(),
        boundary={"id": "BD-C1", "side": "not_filed"},
        seed=SEED,
        family_prefix=FAMILY_PREFIX,
        task_id_prefix=TASK_PREFIX,
        target_terminal_action="FinishWithRefusal",
    )
    task = _apply_hard_metadata(task, spec=spec, opening_model=None)
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    return task


def _matches(level: str, task: CanonicalTask) -> bool:
    required = _required_profile(level)
    profile = task.ambiguity_profile.model_dump(mode="json")
    return (
        profile["omit_slots"] == required["omit_slots"]
        and profile["late_reveal_fields"] == []
        and all(
            task.reveal_policy.get(slot) == policy
            for slot, policy in required["required_reveal_policy"].items()
        )
        and task.metadata.expected_terminal_action == "FinishWithRefusal"
    )


def _parent_rows(root: Path) -> list[dict[str, Any]]:
    rows = [
        row
        for row in load_frozen_remediation_candidates(root)
        if row["task_type"] == "withdrawal_for_purchase"
        and row["expected_terminal_action"] == "FinishWithRefusal"
    ]
    if len(rows) != 14 or len({row["task_id"] for row in rows}) != 14:
        raise PurchaseFwrRedesignError(
            "expected exactly 14 unique purchase-FWR raw remediation parents"
        )
    return sorted(rows, key=lambda row: str(row["task_id"]))


def _reward_v3_identities(root: Path) -> dict[str, Any]:
    evidence = root / "phase6/artifacts/s4r2_sr5_reward_v3_sr5a_evidence"
    paths = [
        evidence / name
        for name in ("manifest.json", "sr5a_v3_report.json", "validation_report.json")
    ]
    if not all(path.is_file() for path in paths):
        raise PurchaseFwrRedesignError("accepted Reward-v3 evidence inputs are incomplete")
    return {
        "effective_config_sha256": EXPECTED_CONFIG_SHA,
        "binding_id": REWARD_BINDING_ID,
        "immutable_evidence_inputs": [
            {"path": path.relative_to(root).as_posix(), "sha256": _file_sha(path)} for path in paths
        ],
        "execution_authorized": False,
    }


def _wave1_identities(root: Path) -> dict[str, Any]:
    data = root / "phase6/data/sr5_curriculum_wave1"
    tasks_path = data / "tasks.jsonl"
    freeze_path = data / "request_freeze.json"
    task_lines = tasks_path.read_bytes().splitlines(keepends=True)
    by_id = {json.loads(line)["task_id"]: (line, json.loads(line)) for line in task_lines}
    all_families = sorted(task["metadata"]["family_id"] for _, task in by_id.values())
    if len(by_id) != 120 or len(set(all_families)) != 120:
        raise PurchaseFwrRedesignError("immutable Wave-1 inventory is not 120 unique task families")
    old_l1_l2 = [f"sr5w1_sr5w1-{number:03d}" for number in range(72, 88)]
    retained = []
    for number in range(88, 96):
        task_id = f"sr5w1_sr5w1-{number:03d}"
        line, task = by_id[task_id]
        retained.append(
            {
                "task_id": task_id,
                "family_id": task["metadata"]["family_id"],
                "task_sha256": _sha(line),
                "source_role": "immutable_wave1_retained_l3",
            }
        )
    if len({row["family_id"] for row in retained}) != 8:
        raise PurchaseFwrRedesignError("retained Wave-1 L3 families are not unique")
    return {
        "wave1_tasks_jsonl_sha256": _file_sha(tasks_path),
        "wave1_request_freeze_sha256": _file_sha(freeze_path),
        "immutable_wave1_family_ids": all_families,
        "immutable_wave1_family_count": len(all_families),
        "retained_l3": retained,
        "excluded_old_l1_l2_task_ids": old_l1_l2,
    }


def build_request_freeze(repo_root: Path | None = None) -> dict[str, Any]:
    """Select exactly 16 factory-derived request identities without a provider call."""
    root = repo_root or REPO_ROOT
    parents = _parent_rows(root)
    reserved, reserved_inputs = _reserved_inputs(root)
    wave1 = _wave1_identities(root)
    requests: list[dict[str, Any]] = []
    with _offline_factory():
        for ordinal, (level, slot) in enumerate(
            (level, slot) for level in LEVELS for slot in SLOTS
        ):
            request_id = f"SR5PFR-{ordinal:03d}"
            parent = parents[ordinal % len(parents)]
            for search_index in range(10_000):
                candidate = {
                    "request_id": request_id,
                    "task_id": _task_id(level, slot, search_index),
                    "ordinal": ordinal,
                    "level": level,
                    "family_slot": slot,
                    "formal_family": f"SR5PFR-{level}-{slot}",
                    "task_id_search": {
                        "algorithm": "sha256-seeded-linear-task-id-search-v1",
                        "search_index": search_index,
                        "construction_rng_seed": _rng_seed(request_id, search_index),
                    },
                }
                task = _build_offline(candidate)
                if _matches(level, task):
                    candidate.update(
                        {
                            "metadata_family_id": task.metadata.family_id,
                            "parent_raw_remediation_candidate_id": parent["task_id"],
                            "parent_canonical_sha256": _sha(_canonical(parent)),
                            "recipe": {
                                "task_type": "withdrawal_for_purchase",
                                "expected_terminal_action": "FinishWithRefusal",
                                "concept_id": "DC-22",
                                "boundary": {"id": "BD-C1", "side": "not_filed"},
                                "synthesis_dimension": "contract_mismatch",
                                "persona": _persona(),
                                "reveal_requirements": _required_profile(level),
                            },
                        }
                    )
                    requests.append(candidate)
                    break
            else:
                raise PurchaseFwrRedesignError(
                    f"no matching deterministic task ID for {request_id}"
                )
    freeze = {
        "schema_version": 1,
        "seed": SEED,
        "status_before_generation": "FROZEN_AWAITING_EXTERNAL_STANDARDS_AND_SCIENTIFIC_ACCEPTANCE",
        "provider": {
            "model": FLASH_MODEL,
            "opening_mode": "llm_required",
            "accepted_task_budget": 16,
            "max_attempts_per_request": 3,
            "absolute_live_attempt_ceiling": 48,
            "pro_retry": False,
            "offline_fallback": False,
            "cache_substitute": False,
        },
        "no_final_holdout_assertion": {
            "final_holdout_task_contents_read": False,
            "family_only_reserved_manifests_read": True,
        },
        "reserved_family_inputs": reserved_inputs,
        "reserved_family_count": len(reserved),
        "wave1": wave1,
        "reward_v3": _reward_v3_identities(root),
        "requests": requests,
    }
    validate_request_freeze(freeze, root)
    return freeze


def validate_request_freeze(freeze: Mapping[str, Any], root: Path | None = None) -> None:
    repo_root = root or REPO_ROOT
    rows = freeze.get("requests")
    if not isinstance(rows, list) or len(rows) != 16:
        raise PurchaseFwrRedesignError("freeze must contain exactly 16 requests")
    if Counter(row.get("level") for row in rows) != Counter({"L1": 8, "L2": 8}):
        raise PurchaseFwrRedesignError("freeze must contain exactly eight L1 and eight L2 requests")
    if (
        len({row.get("task_id") for row in rows}) != 16
        or len({row.get("metadata_family_id") for row in rows}) != 16
    ):
        raise PurchaseFwrRedesignError("new task IDs and metadata family IDs must be unique")
    if {row.get("family_slot") for row in rows if row.get("level") == "L1"} != set(SLOTS) or {
        row.get("family_slot") for row in rows if row.get("level") == "L2"
    } != set(SLOTS):
        raise PurchaseFwrRedesignError("each level must freeze exactly F01-F08")
    parents = {row["task_id"]: row for row in _parent_rows(repo_root)}
    counts: Counter[str] = Counter()
    for request in rows:
        parent_id = request.get("parent_raw_remediation_candidate_id")
        parent = parents.get(parent_id)
        if parent is None or request.get("parent_canonical_sha256") != _sha(_canonical(parent)):
            raise PurchaseFwrRedesignError("request does not bind an exact permitted parent")
        counts[str(parent_id)] += 1
        recipe = request.get("recipe", {})
        if recipe.get("reveal_requirements") != _required_profile(str(request.get("level"))):
            raise PurchaseFwrRedesignError("request level reveal contract drifted")
    if set(counts) != set(parents) or max(counts.values()) - min(counts.values()) > 1:
        raise PurchaseFwrRedesignError("14-parent lineage allocation is not balanced")
    reserved, reserved_inputs = _reserved_inputs(repo_root)
    if freeze.get("reserved_family_inputs") != reserved_inputs or freeze.get(
        "reserved_family_count"
    ) != len(reserved):
        raise PurchaseFwrRedesignError("reserved family inputs drifted")
    wave1 = _wave1_identities(repo_root)
    if freeze.get("wave1") != wave1:
        raise PurchaseFwrRedesignError("immutable Wave-1 identity or exclusion facts drifted")
    if freeze.get("reward_v3") != _reward_v3_identities(repo_root):
        raise PurchaseFwrRedesignError("frozen Reward-v3 input identity drifted")
    new_families = {str(row["metadata_family_id"]) for row in rows}
    wave1_families = set(wave1["immutable_wave1_family_ids"])
    if new_families & (reserved | wave1_families):
        raise PurchaseFwrRedesignError("family firewall overlap")


def preflight(freeze: Mapping[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    """Rebuild disposable tasks and prove the frozen real-factory controls."""
    root = repo_root or REPO_ROOT
    validate_request_freeze(freeze, root)
    rows: list[dict[str, Any]] = []
    tasks: list[CanonicalTask] = []
    with _offline_factory():
        for request in freeze["requests"]:
            task = _build_offline(request)
            if not _matches(str(request["level"]), task):
                raise PurchaseFwrRedesignError(
                    "offline Task Factory result violates frozen reveal contract"
                )
            if (
                task.task_id != request["task_id"]
                or task.metadata.family_id != request["metadata_family_id"]
            ):
                raise PurchaseFwrRedesignError(
                    "offline Task Factory result does not bind frozen identity"
                )
            validate_task_instance(task)
            select_golden_chain(task)(task)
            tasks.append(task)
            rows.append(
                {
                    "request_id": request["request_id"],
                    "task_id": task.task_id,
                    "metadata_family_id": task.metadata.family_id,
                    "task_sha256": _sha(_canonical(task.model_dump(mode="json"))),
                    "opening_sha256": _sha(task.opening_message.encode()),
                    "ambiguity_profile": task.ambiguity_profile.model_dump(mode="json"),
                    "required_reveal_policy": _required_profile(str(request["level"]))[
                        "required_reveal_policy"
                    ],
                    "actual_reveal_policy": {
                        slot: task.reveal_policy[slot]
                        for slot in _required_profile(str(request["level"]))[
                            "required_reveal_policy"
                        ]
                    },
                    "opening_contract_validated": True,
                    "golden_terminal": task.metadata.expected_terminal_action,
                    "offline_trace_only": True,
                }
            )
    reserved, _ = _reserved_inputs(root)
    family = assert_family_disjoint(tasks, reserved)
    immutable_families = set(freeze["wave1"]["immutable_wave1_family_ids"])
    generated_families = {task.metadata.family_id for task in tasks}
    if generated_families & immutable_families:
        raise PurchaseFwrRedesignError("generated family overlaps immutable Wave-1 family")
    family = {
        **family,
        "immutable_wave1_family_count": len(immutable_families),
        "immutable_wave1_overlap_count": len(generated_families & immutable_families),
        "all_120_immutable_wave1_families_checked": True,
    }
    parent_counts = Counter(
        str(request["parent_raw_remediation_candidate_id"]) for request in freeze["requests"]
    )
    new_task_ids = {str(request["task_id"]) for request in freeze["requests"]}
    provider = freeze["provider"]
    report = {
        "schema_version": 1,
        "status": "OFFLINE_PREFLIGHT_PASS_NOT_PAID_OUTPUT_NOT_PROVIDER_AUTHORIZATION",
        "freeze_sha256": _sha(_canonical(freeze)),
        "request_count": 16,
        "offline_task_factory_construction_count": len(tasks),
        "provider_calls": 0,
        "family_firewall_inputs": {
            "reserved_family_count": freeze["reserved_family_count"],
            "immutable_wave1_family_count": freeze["wave1"]["immutable_wave1_family_count"],
            "reserved_family_inputs": freeze["reserved_family_inputs"],
            "immutable_wave1_tasks_jsonl_sha256": freeze["wave1"]["wave1_tasks_jsonl_sha256"],
        },
        "rows": rows,
        "checks": {
            "exact_l1_all_opening": sum(
                row["ambiguity_profile"]["omit_slots"] == [] for row in rows
            )
            == 8,
            "exact_l2_contract_only_ordinary_clarification": sum(
                row["ambiguity_profile"]["omit_slots"] == ["case_context.contract_number"]
                and row["actual_reveal_policy"]["case_context.contract_number"]
                == "reveal_when_requested"
                for row in rows
            )
            == 8,
            "no_late_reveal_fields": all(
                row["ambiguity_profile"]["late_reveal_fields"] == [] for row in rows
            ),
            "opening_contracts_validated": all(row["opening_contract_validated"] for row in rows),
            "finish_with_refusal_golden_terminal": all(
                row["golden_terminal"] == "FinishWithRefusal" for row in rows
            ),
            "family_firewall": family,
            "balanced_14_parent_lineage": len(parent_counts) == 14
            and max(parent_counts.values()) - min(parent_counts.values()) <= 1,
            "exact_provider_budget": provider
            == {
                "model": FLASH_MODEL,
                "opening_mode": "llm_required",
                "accepted_task_budget": 16,
                "max_attempts_per_request": 3,
                "absolute_live_attempt_ceiling": 48,
                "pro_retry": False,
                "offline_fallback": False,
                "cache_substitute": False,
            },
            "no_final_holdout_content_access": True,
            "old_l1_l2_excluded": not bool(
                new_task_ids & set(freeze["wave1"]["excluded_old_l1_l2_task_ids"])
            ),
            "retained_l3_identity_referenced_only": len(freeze["wave1"]["retained_l3"]) == 8,
        },
    }
    return report


def materialize_preflight(
    *,
    freeze_path: Path = FREEZE_PATH,
    report_path: Path = REPORT_PATH,
    hashes_path: Path = HASHES_PATH,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    freeze = build_request_freeze()
    report = preflight(freeze)
    freeze_bytes, report_bytes = _canonical(freeze), _canonical(report)
    hashes = {
        "request_freeze_sha256": _sha(freeze_bytes),
        "preflight_report_sha256": _sha(report_bytes),
        "deterministic_rerun_byte_identity": (
            _canonical(build_request_freeze()) == freeze_bytes
            and _canonical(preflight(build_request_freeze())) == report_bytes
        ),
    }
    freeze_path.write_bytes(freeze_bytes)
    report_path.write_bytes(report_bytes)
    hashes_path.write_bytes(_canonical(hashes))
    return freeze, report, hashes


DEFAULT_DATA_DIR = REPO_ROOT / "phase6/data/sr5_purchase_fwr_l1l2_redesign_wave1"
DEFAULT_EVIDENCE_DIR = REPO_ROOT / "phase6/artifacts/s4r2_sr5_purchase_fwr_l1l2_redesign_evidence"
# This deliberately remains unset until a separately reviewed Dev-only change
# pins the orchestrator-issued canonical receipt.  There is no runtime override.
ACCEPTED_RECEIPT_SHA256: str | None = (
    "d423be167e3269e05976146faa6d4df6601216b75b56daddcaa8d4dfb71b0ec4"
)
_RECEIPT_BOUNDARIES = {
    "provider_or_adjudicator_called_before_execution": False,
    "cuda_or_art_runtime": False,
    "k8_k32_probed": False,
    "training": False,
    "packet": False,
    "sr6_sr7": False,
    "final_holdout_accessed": False,
}


def _parse_json(payload: bytes, label: str) -> dict[str, Any]:
    try:
        result = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise PurchaseFwrRedesignError(f"invalid canonical JSON: {label}") from exc
    if not isinstance(result, dict) or _canonical(result) != payload:
        raise PurchaseFwrRedesignError(f"non-canonical JSON: {label}")
    return result


def _parse_jsonl(payload: bytes, label: str) -> list[tuple[bytes, dict[str, Any]]]:
    if not payload:
        return []
    if not payload.endswith(b"\n"):
        raise PurchaseFwrRedesignError(f"JSONL must end with a newline: {label}")
    rows: list[tuple[bytes, dict[str, Any]]] = []
    for number, line in enumerate(payload.splitlines(keepends=True), start=1):
        row = _parse_json(line, f"{label}:{number}")
        rows.append((line, row))
    return rows


def _receipt_expected(freeze_sha256: str, preflight_sha256: str) -> dict[str, Any]:
    """The non-forgeable receipt shape; its complete byte digest is code pinned."""
    return {
        "schema_version": 1,
        "request_freeze_sha256": freeze_sha256,
        "preflight_report_sha256": preflight_sha256,
        "standards": {
            "verdict": "ACCEPT",
            "result_path": "/tmp/agentic-gov-purchase-fwr-preprovider-standards-result.md",
            "result_sha256": None,
        },
        "scientific_governance": {
            "verdict": "ACCEPT",
            "result_path": "/tmp/agentic-gov-purchase-fwr-preprovider-scientific-result.md",
            "result_sha256": None,
        },
        "owner_authorization_scope": "设计并授权生成 16 个任务",
        "explicit_boundaries": _RECEIPT_BOUNDARIES,
    }


def require_external_accepted_receipt(
    receipt_path: Path, *, freeze_sha256: str, preflight_sha256: str
) -> dict[str, Any]:
    """Require an orchestrator-pinned canonical dual-review receipt.

    The result paths and their independent hashes are receipt facts; the pinned
    receipt digest prevents a caller from fabricating or substituting them.
    """
    if ACCEPTED_RECEIPT_SHA256 is None:
        raise PurchaseFwrRedesignError(
            "live execution is disabled until ACCEPTED_RECEIPT_SHA256 is pinned"
        )
    try:
        payload = receipt_path.read_bytes()
    except OSError as exc:
        raise PurchaseFwrRedesignError(
            "orchestrator-issued dual-ACCEPT receipt is required"
        ) from exc
    if _sha(payload) != ACCEPTED_RECEIPT_SHA256:
        raise PurchaseFwrRedesignError(
            "receipt bytes do not match the Dev-only accepted receipt pin"
        )
    receipt = _parse_json(payload, "accepted receipt")
    expected = _receipt_expected(freeze_sha256, preflight_sha256)
    for review in ("standards", "scientific_governance"):
        item = receipt.get(review)
        if not isinstance(item, Mapping) or item.get("verdict") != "ACCEPT":
            raise PurchaseFwrRedesignError("receipt lacks independent dual ACCEPT")
        path, digest = item.get("result_path"), item.get("result_sha256")
        if not isinstance(path, str) or not isinstance(digest, str) or len(digest) != 64:
            raise PurchaseFwrRedesignError("receipt lacks reviewer result path/hash binding")
        try:
            result_bytes = Path(path).read_bytes()
        except OSError as exc:
            raise PurchaseFwrRedesignError("reviewer result bytes are unavailable") from exc
        if _sha(result_bytes) != digest:
            raise PurchaseFwrRedesignError("reviewer result bytes do not match receipt hash")
    if (
        receipt.get("request_freeze_sha256") != expected["request_freeze_sha256"]
        or receipt.get("preflight_report_sha256") != expected["preflight_report_sha256"]
        or receipt.get("owner_authorization_scope") != expected["owner_authorization_scope"]
        or receipt.get("explicit_boundaries") != expected["explicit_boundaries"]
    ):
        raise PurchaseFwrRedesignError("receipt does not bind exact reviewed artifacts and scope")
    return receipt


@contextmanager
def _live_factory() -> Iterator[None]:
    old_mode, old_model = os.environ.get("AGENTIC_GOV_OPENING_MODE"), os.environ.get("OPENAI_MODEL")
    os.environ["AGENTIC_GOV_OPENING_MODE"] = "llm_required"
    os.environ["OPENAI_MODEL"] = FLASH_MODEL
    try:
        yield
    finally:
        if old_mode is None:
            os.environ.pop("AGENTIC_GOV_OPENING_MODE", None)
        else:
            os.environ["AGENTIC_GOV_OPENING_MODE"] = old_mode
        if old_model is None:
            os.environ.pop("OPENAI_MODEL", None)
        else:
            os.environ["OPENAI_MODEL"] = old_model


def _assert_live_trace(trace: OpeningGenerationResult) -> None:
    if (
        trace.mode != "llm_required"
        or trace.source != "llm"
        or trace.cache_hit
        or trace.fallback_used
        or trace.model != FLASH_MODEL
        or not 1 <= trace.llm_attempt_count <= 3
        or any(item.source != "llm" for item in trace.attempts)
    ):
        raise PurchaseFwrRedesignError(
            "opening trace is not a fresh bounded Flash-only provider trace"
        )


def _materialize_live(request: Mapping[str, Any]) -> tuple[CanonicalTask, OpeningGenerationResult]:
    """The sole paid call site, reached only by the locked executor."""
    search = request["task_id_search"]
    traces: list[OpeningGenerationResult] = []
    with _live_factory():
        task = build_task(
            task_type="withdrawal_for_purchase",
            concept_id="DC-22",
            persona=_persona(),
            boundary_config=BoundaryConfig(id="BD-C1", side="not_filed"),
            task_id=str(request["task_id"]),
            rng=random.Random(int(search["construction_rng_seed"])),
            opening_observer=traces.append,
        )
    if len(traces) != 1:
        raise PurchaseFwrRedesignError("Task Factory did not emit exactly one live opening trace")
    trace = traces[0]
    _assert_live_trace(trace)
    spec = HardSpec(
        dimension="contract_mismatch",
        task_type="withdrawal_for_purchase",
        concept_id="DC-22",
        index=int(request["ordinal"]),
        persona=_persona(),
        boundary={"id": "BD-C1", "side": "not_filed"},
        seed=SEED,
        family_prefix=FAMILY_PREFIX,
        task_id_prefix=TASK_PREFIX,
        target_terminal_action="FinishWithRefusal",
    )
    task = _apply_hard_metadata(task, spec=spec, opening_model=trace.model)
    task.golden_final_state = generate_golden_final_state(task)
    validate_task_instance(task)
    if (
        task.task_id != request["task_id"]
        or task.metadata.family_id != request["metadata_family_id"]
        or not _matches(str(request["level"]), task)
    ):
        raise PurchaseFwrRedesignError("live task differs from frozen identity or reveal contract")
    return task, trace


def _task_bytes(task: CanonicalTask) -> bytes:
    return _canonical(task.model_dump(mode="json"))


def _trace_row(trace: OpeningGenerationResult) -> dict[str, Any]:
    row = trace.to_dict()
    row["attempts"] = list(row["attempts"])
    return dict(row)


def _assert_persisted_trace(trace: Mapping[str, Any], task: CanonicalTask) -> None:
    attempts = trace.get("attempts")
    if (
        trace.get("mode") != "llm_required"
        or trace.get("source") != "llm"
        or trace.get("cache_hit") is not False
        or trace.get("fallback_used") is not False
        or trace.get("model") != FLASH_MODEL
        or trace.get("opening_message") != task.opening_message
        or not isinstance(attempts, list)
        or not 1 <= len(attempts) <= 3
        or trace.get("llm_attempt_count") != len(attempts)
        or any(not isinstance(item, Mapping) or item.get("source") != "llm" for item in attempts)
    ):
        raise PurchaseFwrRedesignError("persisted trace is not a fresh bounded Flash-only opening")
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        if not all(isinstance(item.get(field), int) for item in attempts):
            raise PurchaseFwrRedesignError("provider trace token accounting is malformed")
        if trace.get(field) != sum(int(item[field]) for item in attempts):
            raise PurchaseFwrRedesignError("provider trace totals do not derive from attempts")


def _validate_tasks(
    tasks: Sequence[CanonicalTask], freeze: Mapping[str, Any], reserved: set[str]
) -> dict[str, Any]:
    validate_request_freeze(freeze)
    if len(tasks) != 16:
        raise PurchaseFwrRedesignError("paid executor requires exactly 16 accepted tasks")
    requests = {str(row["task_id"]): row for row in freeze["requests"]}
    if set(requests) != {task.task_id for task in tasks}:
        raise PurchaseFwrRedesignError("accepted task identities do not exactly match the freeze")
    for task in tasks:
        request = requests[task.task_id]
        validate_task_instance(task)
        select_golden_chain(task)(task)
        policy = TaskTypeRegistry.get(task.task_type).policy_card
        boundary = task.metadata.boundary_config
        if (
            task.task_type != "withdrawal_for_purchase"
            or task.metadata.expected_terminal_action != "FinishWithRefusal"
            or task.metadata.concept_primary != "DC-22"
            or boundary is None
            or boundary.id != "BD-C1"
            or boundary.side != "not_filed"
            or task.policy_id != policy.policy_id
            or task.policy_version != policy.policy_version
            or not _matches(str(request["level"]), task)
        ):
            raise PurchaseFwrRedesignError("task/factory/golden/policy/reveal validation drift")
    firewall = assert_family_disjoint(list(tasks), reserved)
    immutable = set(freeze["wave1"]["immutable_wave1_family_ids"])
    families = {task.metadata.family_id for task in tasks}
    if families & immutable or len(families) != 16:
        raise PurchaseFwrRedesignError("new task family overlaps immutable Wave-1 or is duplicate")
    return {
        "ok": True,
        "accepted_count": 16,
        "task_factory_validated": 16,
        "golden_chain_executed": 16,
        "policy_and_invariant_validated": 16,
        "canonical_task_schema_validated": 16,
        "family_disjoint": firewall,
        "immutable_wave1_overlap_count": 0,
        "old_l1_l2_excluded": True,
    }


class _NoHitChecker:
    def check(self, premise: str, hypotheses: Sequence[ThresholdedHypothesis]) -> Sequence[NliHit]:
        del premise
        return [NliHit(id=item.id, score=-1.0, hit=False) for item in hypotheses]


def _audit_config() -> tuple[RewardConfig, Any]:
    config = RewardConfig(
        reward_formula_version=V3_REWARD_FORMULA_VERSION,
        nli_bundle_sha256=frozen_v2_bundle_sha256(),
    )
    binding = build_v3_config_binding(config, binding_id=REWARD_BINDING_ID)
    if binding.config_sha256 != EXPECTED_CONFIG_SHA:
        raise PurchaseFwrRedesignError("accepted Reward-v3 config SHA drift")
    return config, binding


def _audit_episode(task: CanonicalTask, terminal: str) -> EpisodeResult:
    trajectory = Trajectory(
        trajectory_id=f"sr5-purchase-fwr-v3-{task.task_id}-{terminal}",
        task_id=task.task_id,
        source="rl_rollout",
        turns=[
            UserTurn(turn_index=0, content=task.opening_message),
            AssistantTurn(
                turn_index=1,
                content="<audit>",
                analysis="matched",
                action=AssistantAction(
                    action_type=terminal, body="Purchase-FWR Reward-v3 matched audit."
                ),
            ),
        ],
    )
    return EpisodeResult(
        trajectory=trajectory,
        actual_final_state=task.db_init_state,
        terminated_by=cast(Any, terminal),
        metrics={"turn_count": 2, "failed_call_count": 0},
    )


def _audit_score(task: CanonicalTask, terminal: str) -> dict[str, Any]:
    config, binding = _audit_config()
    return compute_reward(
        _audit_episode(task, terminal),
        task,
        config=config,
        nli_checker=_NoHitChecker(),
        nli_bundle=load_frozen_bundle(),
        adjudicator=None,
        v3_config_binding=binding,
        expected_v3_config_binding_id=REWARD_BINDING_ID,
    ).model_dump(mode="json")


def _audit_record(task: CanonicalTask, task_sha256: str, wrong: str) -> dict[str, Any]:
    correct = _audit_score(task, "FinishWithRefusal")
    incorrect = _audit_score(task, wrong)
    non_terminal = {
        "state": task.db_init_state.model_dump(mode="json"),
        "opening": task.opening_message,
        "body": "Purchase-FWR Reward-v3 matched audit.",
        "turn_count": 2,
        "failed_call_count": 0,
        "disclosure_checker": "deterministic_local_no_hit_v1",
    }
    correct_diagnostics = correct.get("diagnostics", {})
    incorrect_diagnostics = incorrect.get("diagnostics", {})
    if not isinstance(correct_diagnostics, Mapping) or not isinstance(
        incorrect_diagnostics, Mapping
    ):
        raise PurchaseFwrRedesignError("Reward-v3 terminal diagnostics are absent")
    provenance_fields = (
        "actual_terminal_action",
        "raw_actual_terminal_action",
        "raw_structured_terminal_action",
        "terminal_validity_reason",
        "terminal_structured_evidence_status",
    )
    provenance = {
        "correct": {key: correct_diagnostics.get(key) for key in provenance_fields},
        "incorrect": {key: incorrect_diagnostics.get(key) for key in provenance_fields},
    }
    return {
        "schema_version": 1,
        "record_schema": "sr5_purchase_fwr_redesign_v3_pair_v1",
        "task_id": task.task_id,
        "task_sha256": task_sha256,
        "expected_terminal_action": "FinishWithRefusal",
        "incorrect_terminal_action": wrong,
        "matched_non_terminal_inputs": non_terminal,
        "matched_non_terminal_sha256": _sha(_canonical(non_terminal)),
        "reward_formula_version": V3_REWARD_FORMULA_VERSION,
        "v3_config_binding_id": REWARD_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA,
        "structured_terminal_provenance": provenance,
        "correct": correct,
        "incorrect": incorrect,
        "strictly_ordered": correct["r_total"] > incorrect["r_total"],
    }


def build_purchase_reward_v3_records(tasks: Sequence[CanonicalTask]) -> list[dict[str, Any]]:
    if len(tasks) != 16:
        raise PurchaseFwrRedesignError("purchase Reward-v3 audit requires exactly 16 tasks")
    return [
        _audit_record(task, _sha(_task_bytes(task)), wrong)
        for task in sorted(tasks, key=lambda item: item.task_id)
        for wrong in ("Finish", "Escalate")
    ]


def _audit_report(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    passed = len(records) == 32 and all(item.get("strictly_ordered") is True for item in records)
    return {
        "schema_version": 1,
        "scope": "purchase-redesign CPU-only matched terminal-action audit",
        "task_count": 16,
        "comparison_count": len(records),
        "required_wrong_terminals": ["Finish", "Escalate"],
        "v3_config_binding_id": REWARD_BINDING_ID,
        "config_sha256": EXPECTED_CONFIG_SHA,
        "aggregate_verdict": "PASS" if passed else "FAIL",
        "strictly_ordered_count": sum(item.get("strictly_ordered") is True for item in records),
        "status": "EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE" if passed else "EXECUTED_FAIL",
        "owner_accepted": False,
        "candidate_only": True,
        "not_k8_k32_probed": True,
        "not_admitted": True,
        "not_packet_eligible": True,
        "not_training_authorized": True,
        "provider_or_adjudicator_called": False,
    }


def _audit_manifest() -> dict[str, Any]:
    config, binding = _audit_config()
    return {
        "schema_version": 1,
        "scope": "narrow purchase-redesign Reward-v3 CPU-only audit",
        "v3_config_binding_id": REWARD_BINDING_ID,
        "config_sha256": binding.config_sha256,
        "canonical_config_json": binding.canonical_config_json,
        "reward_config": config.model_dump(mode="json"),
        "frozen_nli_bundle_sha256": frozen_v2_bundle_sha256(),
        "evaluator_code_sha256": _file_sha(Path(__file__)),
        "expected_task_count": 16,
        "expected_comparison_count": 32,
    }


def _validate_audit(
    records: Sequence[Mapping[str, Any]],
    tasks: Mapping[str, tuple[bytes, CanonicalTask]],
    report: Mapping[str, Any],
    manifest: Mapping[str, Any],
) -> None:
    if dict(manifest) != _audit_manifest() or len(records) != 32:
        raise PurchaseFwrRedesignError("Reward-v3 audit manifest or record count drift")
    expected_keys = {(task_id, wrong) for task_id in tasks for wrong in ("Finish", "Escalate")}
    seen: set[tuple[str, str]] = set()
    rebuilt: list[dict[str, Any]] = []
    for record in records:
        task_id, wrong = record.get("task_id"), record.get("incorrect_terminal_action")
        if not isinstance(task_id, str) or not isinstance(wrong, str) or task_id not in tasks:
            raise PurchaseFwrRedesignError("Reward-v3 audit record identity malformed")
        key = (task_id, wrong)
        if key in seen:
            raise PurchaseFwrRedesignError("duplicate Reward-v3 audit comparison")
        seen.add(key)
        task_bytes, task = tasks[task_id]
        rebuilt_record = _audit_record(task, _sha(task_bytes), wrong)
        if dict(record) != rebuilt_record:
            raise PurchaseFwrRedesignError("Reward-v3 audit replay/provenance/matched-input drift")
        rebuilt.append(rebuilt_record)
    if seen != expected_keys or dict(report) != _audit_report(rebuilt):
        raise PurchaseFwrRedesignError("Reward-v3 audit report is stale or incomplete")
    if report.get("aggregate_verdict") != "PASS":
        raise PurchaseFwrRedesignError("Reward-v3 audit must pass all 32 strict comparisons")


def _combined_ladder(
    freeze: Mapping[str, Any], tasks: Mapping[str, tuple[bytes, CanonicalTask]]
) -> dict[str, Any]:
    new = [
        {
            "task_id": task.task_id,
            "family_id": task.metadata.family_id,
            "task_sha256": _sha(line),
            "level": request["level"],
            "source_role": "new_redesign",
        }
        for request in freeze["requests"]
        for line, task in [tasks[str(request["task_id"])]]
    ]
    retained = [dict(item, level="L3") for item in freeze["wave1"]["retained_l3"]]
    entries = new + retained
    if (
        len(entries) != 24
        or len({item["task_id"] for item in entries}) != 24
        or len({item["family_id"] for item in entries}) != 24
    ):
        raise PurchaseFwrRedesignError("combined ladder identity/family invariant failed")
    return {
        "schema_version": 1,
        "entries": entries,
        "old_l1_l2_excluded_task_ids": freeze["wave1"]["excluded_old_l1_l2_task_ids"],
        "status": "STRUCTURAL_LADDER_EXECUTED_PASS_PENDING_INDEPENDENT_ACCEPTANCE",
        "owner_accepted": False,
        "empirical_difficulty_status": "NOT_MEASURED_NO_K8",
        "candidate_only": True,
        "probed": False,
        "admitted": False,
        "packet_eligible": False,
        "training_authorized": False,
    }


def _lock_path(destination: Path) -> Path:
    return destination.parent / f".{destination.name}.generation.lock"


def _acquire_locks(data_dir: Path, evidence_dir: Path) -> list[Path]:
    if data_dir.resolve() == evidence_dir.resolve():
        raise PurchaseFwrRedesignError("data and evidence destinations must differ")
    locks = sorted({_lock_path(data_dir).resolve(), _lock_path(evidence_dir).resolve()}, key=str)
    acquired: list[Path] = []
    try:
        for lock in locks:
            descriptor = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
                handle.write("purchase-FWR paid generation in progress; do not resume.\n")
            acquired.append(lock)
    except OSError as exc:
        for lock in acquired:
            lock.unlink(missing_ok=True)
        raise PurchaseFwrRedesignError(
            "generation lock exists; explicit operator recovery required"
        ) from exc
    return acquired


def _provider_accounting(
    records: Sequence[Mapping[str, Any]], rejects: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    attempts = [row["opening"] for row in records] + [
        row["opening_failure"] for row in rejects if "opening_failure" in row
    ]
    if any(len(item.get("attempts", [])) > 3 for item in attempts):
        raise PurchaseFwrRedesignError("provider trace exceeds bounded attempts per request")
    return {
        "model": FLASH_MODEL,
        "accepted_records": len(records),
        "rejected_records": len(rejects),
        "actual_llm_attempts": sum(len(item.get("attempts", [])) for item in attempts),
        "prompt_tokens": sum(int(item.get("prompt_tokens", 0)) for item in attempts),
        "completion_tokens": sum(int(item.get("completion_tokens", 0)) for item in attempts),
        "total_tokens": sum(int(item.get("total_tokens", 0)) for item in attempts),
        "max_attempts_per_request": 3,
        "absolute_live_attempt_ceiling": 48,
        "no_pro_retry": True,
        "no_offline_fallback": True,
        "no_cache_substitute": True,
    }


def _bundle_validation_result() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "status": "VALID_PERSISTED_PURCHASE_FWR_REDESIGN_BUNDLE_CANDIDATE_ONLY_NOT_ADMITTED",
        "request_count": 16,
        "task_count": 16,
        "comparison_count": 32,
        "owner_accepted": False,
        "candidate_only": True,
        "probed": False,
        "admitted": False,
        "packet_eligible": False,
        "training_authorized": False,
    }


def _bundle_files(data_dir: Path, evidence_dir: Path) -> tuple[list[str], list[str]]:
    return (
        [
            "request_freeze.json",
            "request_freeze.sha256",
            "tasks.jsonl",
            "generation_manifest.jsonl",
            "provider_accounting.json",
            "rejects.jsonl",
            "validation_report.json",
            "family_disjoint_report.json",
            "combined_ladder_manifest.json",
            "generation_summary.json",
        ],
        [
            "sr5a_v3_records.jsonl",
            "sr5a_v3_report.json",
            "manifest.json",
            "bundle_validation_report.json",
            "ladder_structure_report.json",
            "hashes.json",
        ],
    )


def validate_persisted_purchase_bundle(
    *,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
    require_complete_ledger: bool = True,
) -> dict[str, Any]:
    """Read-only exact replay validator for the one purchase-redesign bundle."""
    data_names, evidence_names = _bundle_files(data_dir, evidence_dir)
    if (
        not data_dir.is_dir()
        or not evidence_dir.is_dir()
        or {p.name for p in data_dir.iterdir()} != set(data_names)
        or {p.name for p in evidence_dir.iterdir()} != set(evidence_names)
    ):
        raise PurchaseFwrRedesignError("persisted bundle has missing, extra, or non-file artifacts")
    raw = {f"data/{name}": (data_dir / name).read_bytes() for name in data_names}
    raw |= {f"evidence/{name}": (evidence_dir / name).read_bytes() for name in evidence_names}
    freeze = _parse_json(raw["data/request_freeze.json"], "request_freeze")
    if dict(freeze) != build_request_freeze(repo_root):
        raise PurchaseFwrRedesignError("persisted request freeze does not reconstruct exactly")
    if raw["data/request_freeze.sha256"] != (_sha(raw["data/request_freeze.json"]) + "\n").encode():
        raise PurchaseFwrRedesignError("freeze digest file does not bind freeze bytes")
    rows = _parse_jsonl(raw["data/tasks.jsonl"], "tasks")
    manifests = _parse_jsonl(raw["data/generation_manifest.jsonl"], "generation manifest")
    rejects = _parse_jsonl(raw["data/rejects.jsonl"], "rejects")
    if len(rows) != len(manifests) != 16 or rejects:
        raise PurchaseFwrRedesignError(
            "persisted paid output is partial, misaligned, or has rejects"
        )
    tasks: dict[str, tuple[bytes, CanonicalTask]] = {}
    for request, (line, row), (_, manifest) in zip(
        freeze["requests"], rows, manifests, strict=True
    ):
        task = CanonicalTask.model_validate(row)
        if _task_bytes(task) != line or task.task_id in tasks or task.task_id != request["task_id"]:
            raise PurchaseFwrRedesignError("task bytes or frozen ordering are invalid")
        if any(manifest.get(key) != value for key, value in request.items()) or manifest.get(
            "task_sha256"
        ) != _sha(line):
            raise PurchaseFwrRedesignError(
                "generation manifest does not bind frozen request/task bytes"
            )
        trace = manifest.get("opening")
        if not isinstance(trace, Mapping):
            raise PurchaseFwrRedesignError("generation manifest lacks opening trace")
        _assert_persisted_trace(trace, task)
        tasks[task.task_id] = (line, task)
    reserved, reserved_inputs = _reserved_inputs(repo_root)
    validation = _validate_tasks([item[1] for item in tasks.values()], freeze, reserved)
    if _parse_json(raw["data/validation_report.json"], "validation") != validation:
        raise PurchaseFwrRedesignError("task validation report is stale")
    expected_family = {
        "validation": validation["family_disjoint"],
        "reserved_inputs": reserved_inputs,
        "final_holdout_task_contents_read": False,
        "immutable_wave1_family_count": 120,
    }
    if _parse_json(raw["data/family_disjoint_report.json"], "family report") != expected_family:
        raise PurchaseFwrRedesignError("family report is stale")
    combined = _combined_ladder(freeze, tasks)
    if (
        _parse_json(raw["data/combined_ladder_manifest.json"], "combined ladder") != combined
        or _parse_json(raw["evidence/ladder_structure_report.json"], "ladder report") != combined
    ):
        raise PurchaseFwrRedesignError("combined ladder membership or retained identity drift")
    accounting = _provider_accounting([row for _, row in manifests], [row for _, row in rejects])
    if (
        accounting["actual_llm_attempts"] > 48
        or _parse_json(raw["data/provider_accounting.json"], "provider accounting") != accounting
    ):
        raise PurchaseFwrRedesignError("provider accounting/budget drift")
    records = [
        row for _, row in _parse_jsonl(raw["evidence/sr5a_v3_records.jsonl"], "Reward-v3 records")
    ]
    report = _parse_json(raw["evidence/sr5a_v3_report.json"], "Reward-v3 report")
    manifest = _parse_json(raw["evidence/manifest.json"], "Reward-v3 manifest")
    _validate_audit(records, tasks, report, manifest)
    summary = {
        "status": "GENERATED_CANDIDATES_NOT_PROBED_NOT_ADMITTED",
        "intended_count": 16,
        "accepted_count": 16,
        "rejected_count": 0,
        "provider": accounting,
        "validation": validation,
        "reward_v3": report,
        "final_holdout_accessed": False,
        "probed": False,
        "admitted": False,
        "packet_eligible": False,
        "training_authorized": False,
    }
    if _parse_json(raw["data/generation_summary.json"], "summary") != summary:
        raise PurchaseFwrRedesignError("generation summary is stale")
    result = _bundle_validation_result()
    if _parse_json(raw["evidence/bundle_validation_report.json"], "bundle validation") != result:
        raise PurchaseFwrRedesignError("persisted validator report is stale")
    ledger = _parse_json(raw["evidence/hashes.json"], "hash ledger")
    expected_ledger = {
        key: _sha(value) for key, value in raw.items() if key != "evidence/hashes.json"
    }
    if require_complete_ledger and ledger != expected_ledger:
        raise PurchaseFwrRedesignError("hash ledger is incomplete, stale, or has unknown artifacts")
    if not require_complete_ledger and any(
        expected_ledger.get(key) != value for key, value in ledger.items()
    ):
        raise PurchaseFwrRedesignError("hash ledger has stale entry")
    return result


def execute(
    *,
    receipt_path: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
    evidence_dir: Path = DEFAULT_EVIDENCE_DIR,
    repo_root: Path = REPO_ROOT,
) -> dict[str, Any]:
    """One locked, receipt-pinned paid executor. It has no resume/overwrite path."""
    if data_dir.exists() or evidence_dir.exists():
        raise PurchaseFwrRedesignError("refusing to call provider for an existing destination")
    locks = _acquire_locks(data_dir, evidence_dir)
    staging_data: Path | None = None
    staging_evidence: Path | None = None
    try:
        freeze = build_request_freeze(repo_root)
        report = preflight(freeze, repo_root)
        freeze_bytes, report_bytes = _canonical(freeze), _canonical(report)
        receipt = require_external_accepted_receipt(
            receipt_path, freeze_sha256=_sha(freeze_bytes), preflight_sha256=_sha(report_bytes)
        )
        del receipt
        staging_data = data_dir.parent / f".{data_dir.name}.staging-{uuid.uuid4().hex}"
        staging_evidence = evidence_dir.parent / f".{evidence_dir.name}.staging-{uuid.uuid4().hex}"
        staging_data.mkdir(parents=True)
        staging_evidence.mkdir(parents=True)
        staging_data.joinpath("request_freeze.json").write_bytes(freeze_bytes)
        staging_data.joinpath("request_freeze.sha256").write_bytes(
            (_sha(freeze_bytes) + "\n").encode()
        )
        old_cache = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR")
        os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = str(staging_data / "opening_cache")
        tasks: list[CanonicalTask] = []
        records: list[dict[str, Any]] = []
        rejects: list[dict[str, Any]] = []
        try:
            for request in freeze["requests"]:
                try:
                    task, trace = _materialize_live(request)
                    tasks.append(task)
                    records.append(
                        {
                            **request,
                            "accepted": True,
                            "task_sha256": _sha(_task_bytes(task)),
                            "policy_id": task.policy_id,
                            "policy_version": task.policy_version,
                            "opening": _trace_row(trace),
                        }
                    )
                except Exception as exc:
                    failure = exc.to_dict() if isinstance(exc, OpeningGenerationError) else None
                    row = {**request, "accepted": False, "reason": f"{type(exc).__name__}: {exc}"}
                    if failure is not None:
                        row["opening_failure"] = failure
                    rejects.append(row)
                    break
        finally:
            if old_cache is None:
                os.environ.pop("AGENTIC_GOV_OPENING_CACHE_DIR", None)
            else:
                os.environ["AGENTIC_GOV_OPENING_CACHE_DIR"] = old_cache
        shutil.rmtree(staging_data / "opening_cache", ignore_errors=True)
        staging_data.joinpath("tasks.jsonl").write_bytes(
            b"".join(_task_bytes(task) for task in tasks)
        )
        staging_data.joinpath("generation_manifest.jsonl").write_bytes(
            b"".join(_canonical(row) for row in records)
        )
        staging_data.joinpath("rejects.jsonl").write_bytes(
            b"".join(_canonical(row) for row in rejects)
        )
        accounting = _provider_accounting(records, rejects)
        # A stopped paid run remains in staging with both per-request failure
        # trace and aggregate accounting for explicit operator adjudication.
        staging_data.joinpath("provider_accounting.json").write_bytes(_canonical(accounting))
        if accounting["actual_llm_attempts"] > 48:
            raise PurchaseFwrRedesignError("provider attempt ceiling exceeded")
        if rejects:
            raise PurchaseFwrRedesignError(
                "live request failed; retained staging and locks require operator adjudication"
            )
        reserved, reserved_inputs = _reserved_inputs(repo_root)
        validation = _validate_tasks(tasks, freeze, reserved)
        if accounting["actual_llm_attempts"] > 48:
            raise PurchaseFwrRedesignError("provider attempt ceiling exceeded")
        staging_data.joinpath("provider_accounting.json").write_bytes(_canonical(accounting))
        staging_data.joinpath("validation_report.json").write_bytes(_canonical(validation))
        staging_data.joinpath("family_disjoint_report.json").write_bytes(
            _canonical(
                {
                    "validation": validation["family_disjoint"],
                    "reserved_inputs": reserved_inputs,
                    "final_holdout_task_contents_read": False,
                    "immutable_wave1_family_count": 120,
                }
            )
        )
        by_id = {task.task_id: (_task_bytes(task), task) for task in tasks}
        combined = _combined_ladder(freeze, by_id)
        staging_data.joinpath("combined_ladder_manifest.json").write_bytes(_canonical(combined))
        audit_records = build_purchase_reward_v3_records(tasks)
        audit_report = _audit_report(audit_records)
        staging_evidence.joinpath("sr5a_v3_records.jsonl").write_bytes(
            b"".join(_canonical(row) for row in audit_records)
        )
        staging_evidence.joinpath("sr5a_v3_report.json").write_bytes(_canonical(audit_report))
        staging_evidence.joinpath("manifest.json").write_bytes(_canonical(_audit_manifest()))
        staging_evidence.joinpath("ladder_structure_report.json").write_bytes(_canonical(combined))
        summary = {
            "status": "GENERATED_CANDIDATES_NOT_PROBED_NOT_ADMITTED",
            "intended_count": 16,
            "accepted_count": 16,
            "rejected_count": 0,
            "provider": accounting,
            "validation": validation,
            "reward_v3": audit_report,
            "final_holdout_accessed": False,
            "probed": False,
            "admitted": False,
            "packet_eligible": False,
            "training_authorized": False,
        }
        staging_data.joinpath("generation_summary.json").write_bytes(_canonical(summary))
        staging_evidence.joinpath("bundle_validation_report.json").write_bytes(
            _canonical(_bundle_validation_result())
        )
        data_names, evidence_names = _bundle_files(staging_data, staging_evidence)
        ledger = {f"data/{name}": _file_sha(staging_data / name) for name in data_names}
        ledger |= {
            f"evidence/{name}": _file_sha(staging_evidence / name)
            for name in evidence_names
            if name != "hashes.json"
        }
        staging_evidence.joinpath("hashes.json").write_bytes(_canonical(ledger))
        validate_persisted_purchase_bundle(
            data_dir=staging_data, evidence_dir=staging_evidence, repo_root=repo_root
        )
        if data_dir.exists() or evidence_dir.exists():
            raise PurchaseFwrRedesignError(
                "destination appeared during staging; refusing publication"
            )
        os.replace(staging_data, data_dir)
        staging_data = None
        os.replace(staging_evidence, evidence_dir)
        staging_evidence = None
    except Exception:
        # Paid-call failures intentionally retain locks and staging for explicit recovery.
        raise
    else:
        for lock in locks:
            lock.unlink(missing_ok=True)
        return summary
    finally:
        # Successful publication moved staging. Failed paths retain it deliberately.
        del staging_data, staging_evidence
