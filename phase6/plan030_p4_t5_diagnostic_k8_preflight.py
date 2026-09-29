"""CPU-only preflight seam for the Plan 030 P4/T5 diagnostic K8.

This module intentionally stops at a deterministic handoff report.  It does
not import a model/runtime backend, inspect GPU state, load a checkpoint,
execute K8, or invoke the legacy C15-only executor.  The frozen
packet is the source of truth; an owner receipt must be a separate,
orchestrator-recorded owner-message artifact bound to that packet before a
future launcher may be considered.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PACKET_PATH = (
    REPO_ROOT / "phase6/artifacts/plan030_p4_t5_audit_evidence/diagnostic_k8_request_packet.json"
)
DEFAULT_TEMPLATE_PATH = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p4_t5_audit_evidence/diagnostic_k8_owner_receipt.template.json"
)
DEFAULT_AMENDMENT_PATH = (
    REPO_ROOT / "phase6/artifacts/plan030_p4_owner_amendment_v1_evidence/owner_amendment_v1.json"
)
DEFAULT_SCHEDULE_PATH = REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_episode_schedule.jsonl"

PROGRAM = "plan030_p4_t5_diagnostic_k8_preflight_v1"
OWNER_RECEIPT_DOCUMENT_TYPE = (
    "ORCHESTRATOR_RECORDED_OWNER_P4_T5_DIAGNOSTIC_K8_AUTHORIZATION_RECEIPT"
)
OWNER_DECISION_SOURCE = "owner message: 授权 diagnostic K8; owner message: cuda server 已开机"
OWNER_DECISION_RECORDED_BY = "orchestrator"
OWNER_SIGNATURE_NOT_PRESENT = "NOT_PRESENT_NOT_FORGED"
CODE_IDENTITY_AUTHORITY_MANIFEST = "MANIFEST_BOUND"
CODE_IDENTITY_AUTHORITY_UNAVAILABLE = "UNAVAILABLE"
REMOTE_ALIAS = "autodl_digitalcnzz"
REMOTE_SOURCE_ROOT = "/root/autodl-tmp/agentic-gov-p4-gpuc-source-c5f0abd"
REMOTE_TREATMENT_PATH = (
    "/root/autodl-tmp/runs/plan030_p4_gpuc/2bdfb5c17994-20260803T133152Z/merged/C15-FWRP2"
)
REMOTE_SYMLINK_RELATIVE_PATH = "phase2/releases/phase2_v1.0-rc2"
RUNTIME_IDENTITY_EVIDENCE_PATH = (
    "phase6/artifacts/plan030_p4_t4_dualgpu_live_evidence/eval/runtime_identity_gate.json"
)
RUNTIME_CONTRACT_REFERENCE = "phase6/plan030_p4_t6_fwrp2_executor.py"
RUNTIME_CONTRACT_LAUNCHER_REFERENCE = (
    "phase6/cuda-packets/PLAN030-P4-GPUC-FWRP2/launch_t5_diagnostic_k8_fwrp2.sh"
)
PACKET_SELF_SHA256 = "53c3373a549f0454d84c1772ab0b7809f1e89fc3311e2fa4750c5e88211bb519"
AMENDMENT_SELF_SHA256 = "f304293762d1ec4115b23cd1b008caea71898b6ee9066947169b0b40c6a960e2"
C15_FWRP2_TREE_SHA256 = "a3079a2100ccec2b1ae5e6f5231a529ea4212d9814af5c6df1a28e5d3d9c1f55"
C15_CONTROL_TREE_SHA256 = "78945fab6837f06c3174605104146c7af6a39755372bec266b71c8ee273cab0f"
SCHEDULE_SHA256 = "2ee42da67feaef8bb9770035df300a3ac384fb30344e61f50c1474cf77442486"
SCHEDULE_ROWS = 192
CANDIDATE_COUNT = 24
K = 8
T5_DIAGNOSTIC_SCOPE: dict[str, Any] = {
    "purpose": "MEASURE_ACTUAL_FROZEN_REWARD_WITHIN_GROUP_VARIANCE",
    "candidate_pool": "24_GRADIENT_AUTHORIZED_BRIDGE_L1_CANDIDATES",
    "treatment": "C15-FWRP2",
    "schedule": "EXACT_FROZEN_T5_24X8_DIAGNOSTIC_ONLY",
    "candidate_count": CANDIDATE_COUNT,
    "k": K,
    "forbidden_eval_only_row_classes": ["probe48", "absdel32"],
    "probe48_eval_only_forbidden": True,
    "absdel32_eval_only_forbidden": True,
    "strict_2_to_6_of_8_targeted": True,
    "minimum_fwr_groups_with_actual_variance": 8,
    "minimum_new_escalate_groups_with_actual_variance": 4,
    "strict_shortfall_requires_new_owner_decision": True,
    "auto_freeze_forbidden": True,
    "future_admission_rule": "EXACT_BINOMIAL_CLOPPER_PEARSON_UCB_LCB_DIAGNOSTIC_BOUND_ONLY",
    "approximate_stop_threshold": "FORBIDDEN_NOT_ENCODED",
    "variance_measurement_status": "PENDING_DIAGNOSTIC_K8_EXECUTION",
}
BRIDGE_FREEZE_ID = "bridge-l1-k8-c15-routing-24x8-r1"
BRIDGE_FREEZE_SHA256 = "bfb8bb3b83928d62d89ca1cfd6e14a89c44d7fa978dc9399c8847ddccca48746"
CANDIDATE_REQUEST_FREEZE_SHA256 = "2dccd19ffec924bf3048034bd69e2b2d1339cb9c93e81b2141b1d002fe2460e5"
CANDIDATE_SEED_SHA256 = "4e4de9c20ad36c577d95cd40c42ab97a441a05396e38a9dcf789211158736a12"
EXECUTION_IDENTITY_SHA256 = "cdd4cce1366c03303cbdf8228ffa6a741e8e4f026309ef694456f2776cf133b2"

LEGACY_EXECUTOR_PATH = "phase6/sr6_bridge_" + "k8_executor.py"
EXPECTED_TASK_IDS = tuple(f"sr6br_l1_{index:03d}" for index in range(CANDIDATE_COUNT))
EXPECTED_NOT_AUTHORIZED = {
    "grpo",
    "training",
    "sft",
    "merge",
    "formal_eval",
    "checkpoint_promotion",
    "bridge32_freeze",
    "commit",
    "push",
    "provider_calls",
}

# These are deliberately namespaced as frozen evidence identities.  No new
# runtime/checkpoint path is invented here; a future owner receipt must supply
# the exact treatment path and a separately hash-bound runtime manifest.
FROZEN_SIMULATOR = {
    "model_tree_sha256": "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a",
    "lora_tree_sha256": "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
    "tokenizer_tree_sha256": "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e",
    "stream1_tree_sha256": "40a57331fdc9839c726eafd24235b7ad5c2b0b4c6ed7944ee15af05092da7ed6",
}
FROZEN_REWARD = {
    "config_sha256": "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9",
    "complete_code_sha256": "d7461d703a1f0f1b9d8bd6750cf68f6320c84f82f8978f89c3988975f80b83e9",
    "terminal_code_sha256": "7cd018c37f74712e934f3c0fa8cd92b9228e92ebfb9aa792f3ec038e2d0f0d4a",
    "binding_code_sha256": "e67daadcb2fb2391a94996dcc463715e3895e0ed418f4bf7da749b16442ee5ed",
}
FROZEN_EVALUATOR = {
    "free_rollout_eval_code_sha256": "e68602f9d7f6d4c42baad9075ebd3533439acabaa2cbd834e16a38e3244f8b8c"
}


class DiagnosticPreflightError(RuntimeError):
    """A frozen packet, receipt, or runtime identity invariant failed closed."""


def canonical(value: Any) -> bytes:
    """Return repository-style canonical JSON bytes."""

    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def file_sha256(path: Path) -> str:
    if not path.is_file() or path.is_symlink():
        raise DiagnosticPreflightError(f"regular file required: {path}")
    return sha256_bytes(path.read_bytes())


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise DiagnosticPreflightError(message)


def _json_object(path: Path, label: str) -> dict[str, Any]:
    _require(path.is_file() and not path.is_symlink(), f"{label} missing or symlink: {path}")
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise DiagnosticPreflightError(f"{label} is not valid JSON: {path}") from exc
    _require(isinstance(value, dict), f"{label} must be a JSON object: {path}")
    assert isinstance(value, dict)
    return value


def _verify_self_hash(payload: Mapping[str, Any], *, field: str, expected: str, label: str) -> None:
    claimed = payload.get(field)
    _require(
        claimed == expected,
        f"{label} self-hash mismatch: {claimed!r}",
    )
    without = dict(payload)
    without.pop(field, None)
    _require(sha256_bytes(canonical(without)) == claimed, f"{label} self-hash drift")


def _tree_sha256(root: Path) -> str:
    _require(root.is_dir() and not root.is_symlink(), f"checkpoint tree missing: {root}")
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not path.is_symlink()
        and not any(
            part.startswith(".") or part == "__pycache__" for part in path.relative_to(root).parts
        )
        and path.suffix != ".pyc"
    )
    _require(
        all(not path.is_symlink() for path in root.rglob("*")),
        f"checkpoint/runtime tree contains symlink: {root}",
    )
    records = [f"{path.relative_to(root).as_posix()}:{file_sha256(path)}" for path in files]
    return sha256_bytes("\n".join(records).encode("utf-8"))


def runtime_source_tree_sha256(root: Path) -> str:
    _require(root.is_dir() and not root.is_symlink(), f"runtime source root missing: {root}")
    records: list[str] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(root)
        if any(part.startswith(".") or part == "__pycache__" for part in relative.parts):
            continue
        if path.suffix == ".pyc":
            continue
        records.append(f"{relative.as_posix()}\0{file_sha256(path)}\n")
    _require(bool(records), f"runtime source root has no regular files: {root}")
    return sha256_bytes("".join(records).encode("utf-8"))


def _load_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    _require(path.is_file() and not path.is_symlink(), f"{label} missing or symlink: {path}")
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        _require(bool(line.strip()), f"blank {label} row: {line_number}")
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise DiagnosticPreflightError(f"invalid {label} row: {line_number}") from exc
        _require(isinstance(value, dict), f"{label} row must be an object: {line_number}")
        assert isinstance(value, dict)
        rows.append(value)
    return rows


def _validate_schedule(path: Path, task_ids: Sequence[str]) -> dict[str, Any]:
    actual_sha = file_sha256(path)
    _require(actual_sha == SCHEDULE_SHA256, "diagnostic schedule SHA mismatch")
    rows = _load_jsonl(path, "diagnostic schedule")
    _require(len(rows) == SCHEDULE_ROWS, f"diagnostic schedule rows: {len(rows)}")
    counts: Counter[str] = Counter()
    for row in rows:
        task_id = str(row.get("task_id"))
        _require(task_id in task_ids, f"schedule task outside frozen candidate pool: {task_id}")
        _require(
            row.get("status") == "K8_EPISODE_PENDING_NOT_EXECUTED", "schedule already executed"
        )
        _require(row.get("panel_role") == "BRIDGE_L1_DIFFICULTY_SCREEN", "schedule panel drift")
        _require(
            row.get("sampling_claim")
            == "BRIDGE_L1_C15_CHECKPOINT_BOUND_K8_DIFFICULTY_SCREEN_NOT_TRAINING",
            "schedule sampling claim drift",
        )
        _require(isinstance(row.get("rollout_index"), int), "schedule rollout index missing")
        _require(0 <= int(row["rollout_index"]) < K, "schedule rollout index outside K8")
        counts[task_id] += 1
    _require(sorted(counts) == sorted(task_ids), "schedule candidate ID set drift")
    _require(
        all(count == K for count in counts.values()), "schedule is not exactly K8 per candidate"
    )
    return {
        "status": "SCHEDULE_BINDING_PASS",
        "path": str(path),
        "sha256": actual_sha,
        "rows": len(rows),
        "candidate_count": len(counts),
        "k": K,
        "all_rows_pending": True,
    }


def _validate_candidate_files(
    packet_bindings: Mapping[str, Any], *, repo_root: Path = REPO_ROOT
) -> dict[str, Any]:
    task_hashes = packet_bindings.get("candidate_task_file_hashes")
    task_ids = packet_bindings.get("candidate_task_ids")
    _require(isinstance(task_hashes, Mapping), "packet candidate task hashes missing")
    _require(isinstance(task_ids, list), "packet candidate task IDs missing")
    assert isinstance(task_hashes, Mapping) and isinstance(task_ids, list)
    _require(len(task_hashes) == CANDIDATE_COUNT, "candidate task hash count drift")
    _require(
        sorted(str(task_id) for task_id in task_ids) == list(EXPECTED_TASK_IDS),
        "candidate ID drift",
    )

    for relative, expected in sorted(task_hashes.items()):
        _require(_is_sha256(expected), f"candidate task digest malformed: {relative}")
        path = repo_root / str(relative)
        _require(file_sha256(path) == expected, f"candidate task digest drift: {relative}")
        task = _json_object(path, "candidate task")
        task_id = str(task.get("task_id"))
        _require(task_id in EXPECTED_TASK_IDS, f"candidate task ID drift: {task_id}")
        _require(task.get("split") == "train", f"candidate is not train-safe: {task_id}")
        metadata = task.get("metadata")
        _require(isinstance(metadata, Mapping), f"candidate metadata missing: {task_id}")
        assert isinstance(metadata, Mapping)
        _require(
            metadata.get("expected_terminal_action") in {"Escalate", "FinishWithRefusal"},
            f"candidate action missing: {task_id}",
        )
    return {
        "status": "CANDIDATE_BINDING_PASS",
        "candidate_count": len(task_hashes),
        "task_ids": list(EXPECTED_TASK_IDS),
        "all_train_split": True,
        "all_task_hashes_match": True,
        "task_file_hashes": dict(task_hashes),
    }


def validate_frozen_packet(
    *,
    packet_path: Path = DEFAULT_PACKET_PATH,
    amendment_path: Path = DEFAULT_AMENDMENT_PATH,
    schedule_path: Path = DEFAULT_SCHEDULE_PATH,
) -> dict[str, Any]:
    """Validate the immutable packet, amendment, schedule, and 24 task files."""

    packet_path = Path(packet_path)
    amendment_path = Path(amendment_path)
    schedule_path = Path(schedule_path)
    packet = _json_object(packet_path, "diagnostic packet")
    _verify_self_hash(
        packet,
        field="diagnostic_packet_self_sha256",
        expected=PACKET_SELF_SHA256,
        label="diagnostic packet",
    )
    amendment = _json_object(amendment_path, "owner amendment")
    _verify_self_hash(
        amendment,
        field="amendment_self_sha256",
        expected=AMENDMENT_SELF_SHA256,
        label="owner amendment",
    )
    _require(
        packet.get("document_type") == "PLAN030_P4_T5_C15_FWRP2_DIAGNOSTIC_K8_REQUEST_PACKET",
        "diagnostic packet document type drift",
    )
    _require(packet.get("executed") is False, "diagnostic packet must remain unexecuted")
    _require(
        packet.get("status") == "FROZEN_CPU_ONLY_NOT_RUN_OWNER_AUTHORIZATION_REQUIRED",
        "packet status drift",
    )
    _require(
        packet.get("amendment_self_sha256") == AMENDMENT_SELF_SHA256,
        "packet amendment self hash drift",
    )
    _require(
        packet.get("amendment_file_sha256") == file_sha256(amendment_path),
        "packet amendment file hash drift",
    )
    _require(
        amendment.get("amendment_self_sha256") == AMENDMENT_SELF_SHA256, "amendment binding drift"
    )

    bindings = packet.get("bindings")
    _require(isinstance(bindings, Mapping), "diagnostic packet bindings missing")
    assert isinstance(bindings, Mapping)
    exact_bindings: dict[str, Any] = {
        "agent_merged_tree_sha256": C15_FWRP2_TREE_SHA256,
        "prior_c15_binding_for_comparison": C15_CONTROL_TREE_SHA256,
        "bridge_freeze_id": BRIDGE_FREEZE_ID,
        "bridge_freeze_sha256": BRIDGE_FREEZE_SHA256,
        "candidate_request_freeze_sha256": CANDIDATE_REQUEST_FREEZE_SHA256,
        "candidate_task_count": CANDIDATE_COUNT,
        "candidate_construction_rng_seed_sha256": CANDIDATE_SEED_SHA256,
        "schedule_sha256": SCHEDULE_SHA256,
        "schedule_rows": SCHEDULE_ROWS,
        "k": K,
        "k8": True,
        "no_held_out_tasks": True,
        "reuse_existing_bridge_l1_tasks_and_seeds": True,
    }
    for key, expected in exact_bindings.items():
        _require(bindings.get(key) == expected, f"packet binding drift: {key}")
    # The frozen packet predates the additive receipt field; its exact scope is
    # still eval-gradient-free because all packet rows are diagnostic-only and
    # the owner boundary forbids training.  Accept omission, reject false.
    _require(bindings.get("no_eval_gradient", True) is True, "packet eval-gradient boundary drift")
    _require(
        bindings.get("candidate_pool_gradient_authorized") is True,
        "candidate class authorization drift",
    )
    _require(
        bindings.get("candidate_task_ids") == list(EXPECTED_TASK_IDS),
        "candidate task IDs are not exact",
    )
    _require(
        packet.get("comparison_design")
        == {
            "arms": ["C15", "C15-FWRP2"],
            "c15_historical_k8_run": "bridgek8_0726_043643",
            "reuse_c15_historical_k8_as_control": True,
            "same_policy_schedule_and_seeds": True,
        },
        "comparison design drift",
    )
    _require(
        EXPECTED_NOT_AUTHORIZED.issubset(set(packet.get("not_authorized", []))),
        "packet authorization boundary drift",
    )
    _require(
        bindings.get("frozen_simulator") == FROZEN_SIMULATOR, "packet simulator identity drift"
    )
    _require(bindings.get("frozen_reward") == FROZEN_REWARD, "packet reward identity drift")
    _require(
        bindings.get("frozen_evaluator") == FROZEN_EVALUATOR, "packet evaluator identity drift"
    )

    schedule = _validate_schedule(schedule_path, EXPECTED_TASK_IDS)
    candidates = _validate_candidate_files(bindings)
    return {
        "status": "PACKET_BINDING_PASS",
        "packet_path": str(packet_path),
        "packet_file_sha256": file_sha256(packet_path),
        "packet_self_sha256": PACKET_SELF_SHA256,
        "amendment_path": str(amendment_path),
        "amendment_file_sha256": file_sha256(amendment_path),
        "amendment_self_sha256": AMENDMENT_SELF_SHA256,
        "control_tree_sha256": C15_CONTROL_TREE_SHA256,
        "treatment_tree_sha256": C15_FWRP2_TREE_SHA256,
        "schedule_path": str(schedule_path),
        "schedule_sha256": schedule["sha256"],
        "schedule_rows": schedule["rows"],
        "candidate_count": candidates["candidate_count"],
        "k": K,
        "no_held_out_tasks": True,
        "no_eval_gradient": True,
        "schedule": schedule,
        "candidates": candidates,
        "frozen_simulator": dict(bindings.get("frozen_simulator") or {}),
        "frozen_reward": dict(bindings.get("frozen_reward") or {}),
        "frozen_evaluator": dict(bindings.get("frozen_evaluator") or {}),
    }


def _expected_authorization(*, diagnostic_k8: bool) -> dict[str, bool]:
    return {
        "diagnostic_k8": diagnostic_k8,
        "grpo": False,
        "training": False,
        "sft": False,
        "formal_eval": False,
        "checkpoint_promotion": False,
        "bridge32_freeze": False,
        "provider_generation": False,
        "commit": False,
        "push": False,
    }


def validate_owner_receipt(
    *,
    receipt_path: Path,
    receipt_sha256: str,
    packet_path: Path = DEFAULT_PACKET_PATH,
    amendment_path: Path = DEFAULT_AMENDMENT_PATH,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
) -> dict[str, Any]:
    """Validate a separate owner receipt bound to the already-frozen packet."""

    packet = validate_frozen_packet(packet_path=packet_path, amendment_path=amendment_path)
    amendment_file_sha = file_sha256(Path(amendment_path))
    receipt_path = Path(receipt_path)
    template_path = Path(template_path)
    _require(
        receipt_path.resolve() != template_path.resolve(),
        "unsigned template cannot be used as owner receipt",
    )
    _require(file_sha256(receipt_path) == receipt_sha256, "owner receipt SHA mismatch")
    receipt = _json_object(receipt_path, "owner receipt")

    _require(
        receipt.get("document_type") == OWNER_RECEIPT_DOCUMENT_TYPE,
        "owner receipt document type mismatch",
    )
    _require(
        receipt.get("status") == "OWNER_APPROVED_DIAGNOSTIC_K8_ONLY",
        "owner receipt is not owner-approved diagnostic K8",
    )
    _require(
        receipt.get("execution_authorized") is True, "owner receipt execution is not authorized"
    )
    _require(receipt.get("diagnostic_k8_authorized") is True, "diagnostic K8 is not authorized")
    _require(
        receipt.get("cuda_authorized") is True, "owner receipt lacks diagnostic CUDA authorization"
    )
    _require(receipt.get("authorizes") == ["diagnostic_k8_only"], "owner receipt scope drift")
    _require(
        receipt.get("diagnostic_scope") == T5_DIAGNOSTIC_SCOPE,
        "owner receipt diagnostic purpose/scope drift",
    )
    _require(
        receipt.get("authorization") == _expected_authorization(diagnostic_k8=True),
        "owner receipt authorization map drift",
    )
    _require(
        receipt.get("diagnostic_packet_self_sha256") == PACKET_SELF_SHA256,
        "owner receipt packet self hash drift",
    )
    _require(
        receipt.get("diagnostic_packet_file_sha256") == packet["packet_file_sha256"],
        "owner receipt packet file hash drift",
    )
    _require(
        receipt.get("amendment_self_sha256") == AMENDMENT_SELF_SHA256,
        "owner receipt amendment self hash drift",
    )
    _require(
        receipt.get("amendment_file_sha256") == amendment_file_sha,
        "owner receipt amendment file hash drift",
    )
    _require(
        isinstance(receipt.get("owner_decision_id"), str) and bool(receipt["owner_decision_id"]),
        "owner decision ID missing",
    )
    _require(
        receipt.get("decision_source") == OWNER_DECISION_SOURCE,
        "owner decision source drift",
    )
    _require(
        receipt.get("decision_recorded_by") == OWNER_DECISION_RECORDED_BY,
        "owner decision recorder drift",
    )
    _require(
        receipt.get("owner_signature") == OWNER_SIGNATURE_NOT_PRESENT,
        "owner signature must be explicitly absent, not forged",
    )
    _require("owner_signature_sha256" not in receipt, "owner signature hash must not be claimed")
    _require("timestamp" not in receipt, "owner-supplied timestamp must not be claimed")

    allowed_true_authorizations = {
        "execution_authorized",
        "diagnostic_k8_authorized",
        "cuda_authorized",
    }
    for key, value in receipt.items():
        if key.endswith("_authorized") and key not in allowed_true_authorizations:
            _require(value is False, f"owner receipt forbidden authorization drift: {key}")
    for key in (
        "grpo_authorized",
        "training_authorized",
        "sft_authorized",
        "merge_authorized",
        "formal_eval_authorized",
        "checkpoint_promotion_authorized",
        "bridge32_freeze_authorized",
        "model_load_authorized",
        "provider_calls_authorized",
        "commit_authorized",
        "push_authorized",
    ):
        _require(receipt.get(key) is False, f"owner receipt forbidden authorization missing: {key}")

    binding = receipt.get("binding")
    _require(isinstance(binding, Mapping), "owner receipt binding missing")
    assert isinstance(binding, Mapping)
    expected = {
        "agent_merged_tree_sha256": C15_FWRP2_TREE_SHA256,
        "c15_control_merged_tree_sha256": C15_CONTROL_TREE_SHA256,
        "c15_historical_execution_identity_sha256": EXECUTION_IDENTITY_SHA256,
        "bridge_freeze_id": BRIDGE_FREEZE_ID,
        "bridge_freeze_sha256": BRIDGE_FREEZE_SHA256,
        "candidate_request_freeze_sha256": CANDIDATE_REQUEST_FREEZE_SHA256,
        "candidate_task_ids": list(EXPECTED_TASK_IDS),
        "candidate_construction_rng_seed_sha256": CANDIDATE_SEED_SHA256,
        "schedule_sha256": SCHEDULE_SHA256,
        "schedule_rows": SCHEDULE_ROWS,
        "diagnostic_agent_rollouts": SCHEDULE_ROWS,
        "historical_c15_control_rollouts": SCHEDULE_ROWS,
        "total_new_rollouts": SCHEDULE_ROWS,
        "k": K,
        "external_provider_call_budget": 0,
        "max_cuda_sessions": 1,
        "no_held_out_tasks": True,
        "no_eval_gradient": True,
    }
    for key, value in expected.items():
        _require(binding.get(key) == value, f"owner receipt binding drift: {key}")
    _require(
        binding.get("candidate_task_file_digests") == packet["candidates"].get("task_file_hashes"),
        "owner receipt candidate digest drift",
    )
    for key in (
        "treatment_checkpoint_path",
        "treatment_runtime_manifest_path",
    ):
        _require(
            isinstance(binding.get(key), str) and bool(binding[key]),
            f"owner receipt missing exact path: {key}",
        )
    _require(
        binding.get("treatment_checkpoint_tree_sha256") == C15_FWRP2_TREE_SHA256,
        "owner receipt treatment tree drift",
    )
    _require(
        _is_sha256(binding.get("treatment_runtime_manifest_sha256")),
        "owner receipt runtime manifest hash missing",
    )
    return {
        "status": "OWNER_RECEIPT_VALID_DIAGNOSTIC_K8_ONLY",
        "receipt_path": str(receipt_path),
        "receipt_sha256": receipt_sha256,
        "diagnostic_k8_authorized": True,
        "cuda_authorized": True,
        "grpo_authorized": False,
        "training_authorized": False,
        "formal_eval_authorized": False,
        "model_load_authorized": False,
        "provider_calls_authorized": False,
        "decision_source": OWNER_DECISION_SOURCE,
        "decision_recorded_by": OWNER_DECISION_RECORDED_BY,
        "owner_signature": OWNER_SIGNATURE_NOT_PRESENT,
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
        "binding": dict(binding),
    }


def _runtime_manifest_check(
    *,
    manifest_path: Path,
    checkpoint_path: Path,
    packet_binding: Mapping[str, Any],
    expected_manifest_sha256: str | None,
) -> dict[str, Any]:
    actual_manifest_sha = file_sha256(manifest_path)
    if expected_manifest_sha256 is not None:
        _require(actual_manifest_sha == expected_manifest_sha256, "runtime manifest SHA mismatch")
    manifest = _json_object(manifest_path, "FWRP2 runtime manifest")
    _require(
        manifest.get("document_type") == "PLAN030_P4_T5_DIAGNOSTIC_K8_RUNTIME_MANIFEST",
        "runtime manifest document type drift",
    )
    _require(manifest.get("program") == PROGRAM, "runtime manifest program drift")
    _require(manifest.get("agent_label") == "C15-FWRP2", "runtime manifest agent label drift")
    _require(
        manifest.get("agent_merged_tree_sha256") == C15_FWRP2_TREE_SHA256,
        "runtime manifest treatment tree drift",
    )
    _require(
        manifest.get("checkpoint_tree_sha256") == C15_FWRP2_TREE_SHA256,
        "runtime manifest checkpoint tree drift",
    )
    _require(
        manifest.get("checkpoint_path") == str(checkpoint_path),
        "runtime manifest checkpoint path drift",
    )
    _require(manifest.get("no_held_out_tasks") is True, "runtime manifest held-out scope drift")
    _require(manifest.get("no_eval_gradient") is True, "runtime manifest eval-gradient scope drift")
    _require(
        manifest.get("external_provider_call_budget") == 0, "runtime manifest provider budget drift"
    )
    for section, expected in (
        ("frozen_simulator", FROZEN_SIMULATOR),
        ("frozen_reward", FROZEN_REWARD),
        ("frozen_evaluator", FROZEN_EVALUATOR),
    ):
        _require(manifest.get(section) == expected, f"runtime manifest {section} drift")
    source_root = manifest.get("runtime_source_root")
    source_files = manifest.get("runtime_source_files")
    _require(isinstance(source_root, str) and bool(source_root), "runtime source root missing")
    _require(
        isinstance(source_files, Mapping) and bool(source_files),
        "runtime source file hashes missing",
    )
    _require(
        _is_sha256(manifest.get("runtime_source_tree_sha256")), "runtime source tree hash missing"
    )
    assert isinstance(source_root, str)
    assert isinstance(source_files, Mapping)
    root = Path(source_root)
    _require(root.is_dir() and not root.is_symlink(), f"runtime source root unavailable: {root}")
    observed_files: dict[str, str] = {}
    for relative, expected in sorted(source_files.items()):
        _require(_is_sha256(expected), f"runtime source digest malformed: {relative}")
        source = root / str(relative)
        observed_files[str(relative)] = file_sha256(source)
        _require(
            observed_files[str(relative)] == expected, f"runtime source digest drift: {relative}"
        )
    _require(
        runtime_source_tree_sha256(root) == manifest["runtime_source_tree_sha256"],
        "runtime source tree drift",
    )
    observed_checkpoint_sha = _tree_sha256(checkpoint_path)
    _require(
        observed_checkpoint_sha == C15_FWRP2_TREE_SHA256,
        "exact C15-FWRP2 checkpoint tree unavailable",
    )
    _require(
        packet_binding.get("treatment_tree_sha256") == C15_FWRP2_TREE_SHA256,
        "packet treatment tree mismatch",
    )
    return {
        "status": "FWRP2_RUNTIME_BINDING_PASS",
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_tree_sha256": observed_checkpoint_sha,
        "runtime_manifest_path": str(manifest_path),
        "runtime_manifest_sha256": actual_manifest_sha,
        "runtime_source_tree_sha256": manifest["runtime_source_tree_sha256"],
        "runtime_source_files": len(source_files),
        "code_identity_authority": CODE_IDENTITY_AUTHORITY_MANIFEST,
    }


def _inventory_tree_sha256(file_digests: Mapping[str, Any], *, exclude_dot_components: bool) -> str:
    records: list[str] = []
    for relative, digest in sorted(file_digests.items()):
        _require(
            isinstance(relative, str) and bool(relative) and not relative.startswith("/"),
            "inventory path drift",
        )
        if exclude_dot_components and any(part.startswith(".") for part in Path(relative).parts):
            continue
        _require(_is_sha256(digest), f"inventory digest malformed: {relative}")
        records.append(f"{relative}\0{digest}\n")
    _require(bool(records), "inventory has no accepted regular files")
    return sha256_bytes("".join(records).encode("utf-8"))


def _inventory_colon_tree_sha256(file_digests: Mapping[str, Any]) -> str:
    records: list[str] = []
    for relative, digest in sorted(file_digests.items()):
        _require(
            isinstance(relative, str) and bool(relative) and not relative.startswith("/"),
            "inventory path drift",
        )
        _require(_is_sha256(digest), f"inventory digest malformed: {relative}")
        records.append(f"{relative}:{digest}")
    _require(bool(records), "inventory has no regular files")
    return sha256_bytes("\n".join(records).encode("utf-8"))


def _validate_inventory_root(
    payload: Mapping[str, Any], *, label: str, expected_path: str | None = None
) -> dict[str, Any]:
    path = payload.get("path")
    _require(isinstance(path, str) and bool(path), f"{label} path missing")
    if expected_path is not None:
        _require(path == expected_path, f"{label} path drift")
    file_digests = payload.get("file_digests")
    _require(isinstance(file_digests, Mapping), f"{label} file ledger missing")
    assert isinstance(file_digests, Mapping)
    file_count = payload.get("file_count")
    _require(
        isinstance(file_count, int) and file_count == len(file_digests), f"{label} file count drift"
    )
    _require(
        payload.get("inventory_tree_sha256") == _inventory_colon_tree_sha256(file_digests),
        f"{label} inventory tree drift",
    )
    _require(
        payload.get("tree_sha256")
        == _inventory_tree_sha256(file_digests, exclude_dot_components=True),
        f"{label} accepted tree drift",
    )
    return dict(payload)


def validate_remote_runtime_manifest(
    *, manifest_path: Path, expected_manifest_sha256: str | None = None
) -> dict[str, Any]:
    """Validate additive remote CPU inventory; never probes or reaches the host."""

    actual_sha = file_sha256(Path(manifest_path))
    if expected_manifest_sha256 is not None:
        _require(actual_sha == expected_manifest_sha256, "remote runtime manifest SHA mismatch")
    manifest = _json_object(Path(manifest_path), "remote runtime manifest")
    _require(
        manifest.get("document_type") == "PLAN030_P4_T5_REMOTE_RUNTIME_MANIFEST",
        "remote runtime manifest document type drift",
    )
    _require(manifest.get("program") == PROGRAM, "remote runtime manifest program drift")
    _require(manifest.get("remote_alias") == REMOTE_ALIAS, "remote runtime alias drift")
    remote_host = manifest.get("remote_host")
    _require(isinstance(remote_host, str) and bool(remote_host), "remote runtime host missing")
    assert isinstance(remote_host, str)
    _require(
        manifest.get("code_identity_authority") == CODE_IDENTITY_AUTHORITY_MANIFEST,
        "remote runtime code identity authority drift",
    )
    _require(manifest.get("execution_started") is False, "remote runtime execution claim drift")
    _require(manifest.get("model_loaded") is False, "remote runtime model-load claim drift")
    _require(manifest.get("provider_calls") == 0, "remote runtime provider count drift")
    _require(manifest.get("training") is False, "remote runtime training claim drift")
    _require(manifest.get("formal_eval") is False, "remote runtime formal-eval claim drift")
    _require(manifest.get("bridge32_freeze") is False, "remote runtime Bridge-32 claim drift")
    _require(manifest.get("enable_lora") is False, "remote runtime enable_lora drift")
    _require(manifest.get("episode_count") == SCHEDULE_ROWS, "remote runtime episode count drift")
    _require(
        manifest.get("worker_episode_counts") == {"0": 96, "1": 96},
        "remote runtime partition drift",
    )
    _require(manifest.get("max_cuda_sessions") == 1, "remote runtime session ceiling drift")
    _require(
        manifest.get("external_provider_call_budget") == 0, "remote runtime provider budget drift"
    )
    _require(
        manifest.get("diagnostic_scope") == T5_DIAGNOSTIC_SCOPE,
        "remote runtime diagnostic purpose/scope drift",
    )
    _require(
        manifest.get("runtime_identity_evidence_path") == RUNTIME_IDENTITY_EVIDENCE_PATH,
        "runtime identity evidence path drift",
    )
    evidence_path = REPO_ROOT / RUNTIME_IDENTITY_EVIDENCE_PATH
    _require(
        manifest.get("runtime_identity_evidence_sha256") == file_sha256(evidence_path),
        "runtime identity evidence SHA drift",
    )

    treatment = manifest.get("treatment_inventory")
    _require(isinstance(treatment, Mapping), "remote treatment inventory missing")
    assert isinstance(treatment, Mapping)
    treatment_checked = _validate_inventory_root(
        treatment, label="remote treatment", expected_path=REMOTE_TREATMENT_PATH
    )
    _require(
        treatment_checked.get("tree_sha256") == C15_FWRP2_TREE_SHA256,
        "remote treatment is not exact C15-FWRP2 tree",
    )

    source = manifest.get("runtime_source_inventory")
    _require(isinstance(source, Mapping), "remote source inventory missing")
    assert isinstance(source, Mapping)
    source_checked = _validate_inventory_root(
        source, label="remote runtime source", expected_path=REMOTE_SOURCE_ROOT
    )
    source_git_head = manifest.get("source_git_head")
    _require(
        isinstance(source_git_head, str) and len(source_git_head) == 40,
        "remote source git head missing",
    )
    assert isinstance(source_git_head, str)
    source_status_count = manifest.get("source_git_status_count")
    _require(
        isinstance(source_status_count, int) and source_status_count >= 0,
        "remote source git status count missing",
    )
    if source_status_count:
        _require(
            manifest.get("source_status_authority") == CODE_IDENTITY_AUTHORITY_MANIFEST,
            "uncommitted remote source requires manifest authority",
        )
    symlinks = source_checked.get("symlinks")
    _require(
        isinstance(symlinks, list) and len(symlinks) == 1, "remote source symlink inventory drift"
    )
    assert isinstance(symlinks, list)
    link = symlinks[0]
    _require(
        isinstance(link, Mapping)
        and link.get("relative_path") == REMOTE_SYMLINK_RELATIVE_PATH
        and link.get("resolved_path") == "/root/agentic-gov/phase2/releases/phase2_v1.0-rc2",
        "remote source symlink binding drift",
    )
    target = manifest.get("runtime_source_symlink_target_inventory")
    _require(isinstance(target, Mapping), "remote source symlink target inventory missing")
    assert isinstance(target, Mapping)
    _validate_inventory_root(
        target,
        label="remote source symlink target",
        expected_path="/root/agentic-gov/phase2/releases/phase2_v1.0-rc2",
    )
    return {
        "status": "REMOTE_RUNTIME_MANIFEST_PASS",
        "manifest_path": str(manifest_path),
        "manifest_sha256": actual_sha,
        "code_identity_authority": CODE_IDENTITY_AUTHORITY_MANIFEST,
        "remote_alias": REMOTE_ALIAS,
        "remote_host": remote_host,
        "source_git_head": source_git_head,
        "source_tree_sha256": source_checked["tree_sha256"],
        "treatment_tree_sha256": treatment_checked["tree_sha256"],
        "execution_started": False,
        "model_loaded": False,
        "provider_calls": 0,
        "training": False,
        "formal_eval": False,
        "bridge32_freeze": False,
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
    }


def build_static_runtime_handoff(
    *,
    manifest_path: Path,
    manifest_sha256: str,
    owner_receipt_path: Path,
    owner_receipt_sha256: str,
    local_t5_files: Mapping[str, str],
) -> dict[str, Any]:
    """Build review-only handoff; never syncs, launches, or invokes P4 runtime."""

    manifest = validate_remote_runtime_manifest(
        manifest_path=manifest_path, expected_manifest_sha256=manifest_sha256
    )
    receipt = validate_owner_receipt(
        receipt_path=owner_receipt_path,
        receipt_sha256=owner_receipt_sha256,
        template_path=DEFAULT_TEMPLATE_PATH,
    )
    return {
        "schema_version": 1,
        "document_type": "ORCHESTRATOR_RECORDED_P4_T5_STATIC_RUNTIME_HANDOFF",
        "status": "READY_FOR_INDEPENDENT_REVIEW_STATIC_ONLY",
        "manifest": manifest,
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
        "owner_receipt": {
            "path": str(owner_receipt_path),
            "sha256": owner_receipt_sha256,
            "decision_source": receipt["decision_source"],
            "decision_recorded_by": receipt["decision_recorded_by"],
        },
        "runtime_lane_dependency": {
            "status": "BLOCKED_CROSS_LANE_RUNTIME_DEPENDENCY",
            "reason": "P4-T5 may not implement or invoke the accepted P4 runtime lane; independent runtime-lane review and later owner-gated execution remain required.",
            "accepted_contract": RUNTIME_CONTRACT_REFERENCE,
            "accepted_launcher_reference": RUNTIME_CONTRACT_LAUNCHER_REFERENCE,
            "invoked": False,
            "command": None,
        },
        "rule2_sync": {
            "status": "TRANSFER_PLAN_ONLY_NOT_EXECUTED",
            "source_authority": CODE_IDENTITY_AUTHORITY_MANIFEST,
            "remote_source_git_head": manifest["source_git_head"],
            "local_t5_uncommitted_files": dict(local_t5_files),
            "remote_write_performed": False,
            "requires_exact_file_hashes_before_any_transfer": True,
        },
        "execution": {
            "started": False,
            "model_loaded": False,
            "provider_calls": 0,
            "training": False,
            "formal_eval": False,
            "bridge32_freeze": False,
            "commit": False,
            "push": False,
        },
    }


def inspect_runtime_inputs(
    *,
    packet_binding: Mapping[str, Any],
    checkpoint_path: Path | None,
    runtime_manifest_path: Path | None,
    expected_runtime_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Check only CPU-visible exact runtime inputs; never invent missing paths."""

    blockers: list[str] = []
    checkpoint_result: dict[str, Any]
    manifest_result: dict[str, Any]

    if runtime_manifest_path is None:
        blockers.append("FWRP2_RUNTIME_MANIFEST_UNAVAILABLE")
        manifest_result = {
            "status": "RUNTIME_MANIFEST_PATH_NOT_SUPPLIED",
            "path": None,
            "code_identity_authority": CODE_IDENTITY_AUTHORITY_UNAVAILABLE,
        }
    elif checkpoint_path is None:
        blockers.append("FWRP2_RUNTIME_MANIFEST_UNAVAILABLE")
        manifest_result = {
            "status": "RUNTIME_MANIFEST_BLOCKED_UNTIL_CHECKPOINT_PATH_BOUND",
            "path": str(runtime_manifest_path),
            "code_identity_authority": CODE_IDENTITY_AUTHORITY_UNAVAILABLE,
        }
    else:
        try:
            manifest_result = _runtime_manifest_check(
                manifest_path=Path(runtime_manifest_path),
                checkpoint_path=Path(checkpoint_path),
                packet_binding=packet_binding,
                expected_manifest_sha256=expected_runtime_manifest_sha256,
            )
        except DiagnosticPreflightError as exc:
            blockers.append("FWRP2_RUNTIME_MANIFEST_UNAVAILABLE")
            manifest_result = {
                "status": "RUNTIME_MANIFEST_BLOCKED",
                "path": str(runtime_manifest_path),
                "reason": str(exc),
                "code_identity_authority": CODE_IDENTITY_AUTHORITY_UNAVAILABLE,
            }

    if checkpoint_path is None:
        blockers.append("FWRP2_CHECKPOINT_TREE_UNAVAILABLE")
        checkpoint_result = {"status": "CHECKPOINT_PATH_NOT_SUPPLIED", "path": None}
    else:
        checkpoint_path = Path(checkpoint_path)
        try:
            observed = _tree_sha256(checkpoint_path)
            _require(
                observed == C15_FWRP2_TREE_SHA256, "exact C15-FWRP2 checkpoint tree unavailable"
            )
            checkpoint_result = {
                "status": "CHECKPOINT_TREE_PASS",
                "path": str(checkpoint_path),
                "tree_sha256": observed,
            }
        except DiagnosticPreflightError as exc:
            blockers.append("FWRP2_CHECKPOINT_TREE_UNAVAILABLE")
            checkpoint_result = {
                "status": "CHECKPOINT_TREE_BLOCKED",
                "path": str(checkpoint_path),
                "reason": str(exc),
            }
    return {
        "status": "FWRP2_RUNTIME_BINDING_PASS" if not blockers else "FWRP2_RUNTIME_UNAVAILABLE",
        "checkpoint_path": str(checkpoint_path) if checkpoint_path is not None else None,
        "runtime_manifest_path": str(runtime_manifest_path)
        if runtime_manifest_path is not None
        else None,
        "checkpoint": checkpoint_result,
        "runtime_manifest": manifest_result,
        "code_identity_authority": (
            manifest_result.get("code_identity_authority")
            if not blockers
            else CODE_IDENTITY_AUTHORITY_UNAVAILABLE
        ),
        "blocker_codes": list(dict.fromkeys(blockers)),
    }


def build_launcher_spec(*, report: Mapping[str, Any]) -> dict[str, Any]:
    """Return a non-executable launcher handoff; no command is constructed here."""

    ready = report.get("status") == "READY_FOR_DIAGNOSTIC_K8_HANDOFF"
    return {
        "status": "LAUNCHER_SPEC_READY_NO_EXECUTION" if ready else "LAUNCHER_BLOCKED",
        "program": PROGRAM,
        "command": None,
        "execution_started": False,
        "cuda_authorized": False,
        "legacy_executor_reuse": False,
        "next_step": (
            "A separately reviewed exact FWRP2 runtime launcher is required; this CPU seam never executes it."
        ),
    }


def _template_status(template_path: Path, packet_binding: Mapping[str, Any]) -> dict[str, Any]:
    try:
        template = _json_object(template_path, "owner receipt template")
        _require(
            template.get("document_type") == "PLAN030_P4_T5_DIAGNOSTIC_K8_OWNER_RECEIPT_TEMPLATE",
            "receipt template document type drift",
        )
        _require(
            template.get("status") == "TEMPLATE_NOT_SIGNED_EXECUTION_NOT_AUTHORIZED",
            "receipt template status drift",
        )
        _require(
            template.get("diagnostic_packet_self_sha256") == packet_binding["packet_self_sha256"],
            "template packet self hash drift",
        )
        _require(
            template.get("diagnostic_k8_authorized") is False,
            "template must not authorize diagnostic K8",
        )
        _require(template.get("cuda_authorized") is False, "template must not authorize CUDA")
        return {"status": "UNSIGNED_TEMPLATE_PRESENT", "path": str(template_path)}
    except DiagnosticPreflightError as exc:
        return {
            "status": "UNSIGNED_TEMPLATE_INVALID",
            "path": str(template_path),
            "reason": str(exc),
        }


def cpu_preflight(
    *,
    packet_path: Path = DEFAULT_PACKET_PATH,
    amendment_path: Path = DEFAULT_AMENDMENT_PATH,
    template_path: Path = DEFAULT_TEMPLATE_PATH,
    schedule_path: Path = DEFAULT_SCHEDULE_PATH,
    receipt_path: Path | None = None,
    receipt_sha256: str | None = None,
    checkpoint_path: Path | None = None,
    runtime_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Build a deterministic blocker/readiness report without crossing CUDA."""

    packet_result: dict[str, Any]
    packet_error: str | None = None
    try:
        packet_result = validate_frozen_packet(
            packet_path=packet_path,
            amendment_path=amendment_path,
            schedule_path=schedule_path,
        )
    except DiagnosticPreflightError as exc:
        packet_error = str(exc)
        packet_result = {"status": "PACKET_BINDING_BLOCKED", "reason": packet_error}

    template_result = (
        _template_status(Path(template_path), packet_result)
        if packet_error is None
        else {
            "status": "NOT_CHECKED_PACKET_BLOCKED",
            "path": str(template_path),
        }
    )
    receipt_result: dict[str, Any]
    if receipt_path is None or receipt_sha256 is None:
        receipt_result = {
            "status": "OWNER_RECEIPT_MISSING",
            "template_status": template_result["status"],
            "path": str(receipt_path) if receipt_path is not None else None,
        }
        receipt_error_codes = ["OWNER_RECEIPT_NOT_MATERIALIZED"]
    else:
        try:
            receipt_result = validate_owner_receipt(
                receipt_path=receipt_path,
                receipt_sha256=receipt_sha256,
                packet_path=packet_path,
                amendment_path=amendment_path,
                template_path=template_path,
            )
            receipt_error_codes = []
            binding = receipt_result["binding"]
            if checkpoint_path is None:
                bound_path = binding.get("treatment_checkpoint_path")
                if isinstance(bound_path, str):
                    checkpoint_path = Path(bound_path)
            if runtime_manifest_path is None:
                bound_path = binding.get("treatment_runtime_manifest_path")
                if isinstance(bound_path, str):
                    runtime_manifest_path = Path(bound_path)
        except DiagnosticPreflightError as exc:
            receipt_result = {"status": "OWNER_RECEIPT_BLOCKED", "reason": str(exc)}
            receipt_error_codes = ["OWNER_RECEIPT_INVALID_OR_UNBOUND"]

    if packet_error is None:
        runtime_result = inspect_runtime_inputs(
            packet_binding=packet_result,
            checkpoint_path=checkpoint_path,
            runtime_manifest_path=runtime_manifest_path,
            expected_runtime_manifest_sha256=(
                receipt_result.get("binding", {}).get("treatment_runtime_manifest_sha256")
                if receipt_result.get("status") == "OWNER_RECEIPT_VALID_DIAGNOSTIC_K8_ONLY"
                else None
            ),
        )
    else:
        runtime_result = {
            "status": "NOT_CHECKED_PACKET_BLOCKED",
            "blocker_codes": ["PACKET_BINDING_BLOCKED"],
            "checkpoint_path": None,
            "runtime_manifest_path": None,
            "code_identity_authority": CODE_IDENTITY_AUTHORITY_UNAVAILABLE,
        }

    blockers = list(receipt_error_codes)
    if packet_error is not None:
        blockers.insert(0, "PACKET_BINDING_INVALID")
    blockers.extend(runtime_result.get("blocker_codes", []))
    blockers = list(dict.fromkeys(blockers))
    all_ready = not blockers
    report: dict[str, Any] = {
        "status": "READY_FOR_DIAGNOSTIC_K8_HANDOFF" if all_ready else "BLOCKED_FAIL_CLOSED",
        "program": PROGRAM,
        "packet": packet_result,
        "receipt": receipt_result,
        "runtime": runtime_result,
        "template": template_result,
        "blocker_codes": blockers,
        "legacy_executor_reuse": {
            "status": "FORBIDDEN_NOT_REUSED",
            "allowed": False,
            "path": LEGACY_EXECUTOR_PATH,
            "reason": "legacy executor is C15-bound and is not an FWRP2 runtime identity",
        },
        "scope": {
            "arms": ["C15", "C15-FWRP2"],
            "control": "historical C15 K8 evidence only",
            "new_treatment_rollouts": SCHEDULE_ROWS,
            "held_out_tasks": False,
            "eval_gradient": False,
            "provider_budget": 0,
            "max_cuda_sessions": 1,
            "k": K,
            "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
        },
        "diagnostic_scope": dict(T5_DIAGNOSTIC_SCOPE),
        "cpu_preflight_ready": all_ready,
        "receipt_ready": receipt_result.get("status") == "OWNER_RECEIPT_VALID_DIAGNOSTIC_K8_ONLY",
        "cuda_authorized": False,
        "model_load_authorized": False,
        "provider_calls_authorized": False,
        "execution": {"started": False, "actual": False, "k8_executed": False},
    }
    report["launcher"] = build_launcher_spec(report=report)
    return report


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU-only P4/T5 diagnostic K8 preflight")
    parser.add_argument("--packet", type=Path, default=DEFAULT_PACKET_PATH)
    parser.add_argument("--amendment", type=Path, default=DEFAULT_AMENDMENT_PATH)
    parser.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE_PATH)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE_PATH)
    parser.add_argument("--owner-receipt", type=Path)
    parser.add_argument("--owner-receipt-sha256")
    parser.add_argument("--fwrp2-checkpoint", type=Path)
    parser.add_argument("--runtime-manifest", type=Path)
    args = parser.parse_args(list(argv) if argv is not None else None)
    report = cpu_preflight(
        packet_path=args.packet,
        amendment_path=args.amendment,
        template_path=args.template,
        schedule_path=args.schedule,
        receipt_path=args.owner_receipt,
        receipt_sha256=args.owner_receipt_sha256,
        checkpoint_path=args.fwrp2_checkpoint,
        runtime_manifest_path=args.runtime_manifest,
    )
    print(canonical(report).decode(), end="")
    return 0 if report["status"] == "READY_FOR_DIAGNOSTIC_K8_HANDOFF" else 2


if __name__ == "__main__":
    raise SystemExit(main())
