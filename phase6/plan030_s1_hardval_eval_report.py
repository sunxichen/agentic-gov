"""Plan030 S1 hard_val dual-checkpoint report layer (CPU only).

Thin adapter over ``phase6.paired_checkpoint_eval`` bootstrap / paired deltas.
Adds required stratification by action × trigger_family × family_bucket × validity.
Never pools valid and invalid tasks into a single 0/N summary.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from phase6.paired_checkpoint_eval import (
    ARM_FINAL as PAIRED_ARM_FINAL,
)
from phase6.paired_checkpoint_eval import (
    ARM_SFT as PAIRED_ARM_SFT,
)
from phase6.paired_checkpoint_eval import (
    compute_task_paired_deltas,
    family_clustered_bootstrap_ci,
)

# Keep this CPU report importable without the freeze builder's runtime imports.
ARMS = ("sft", "c15")
SFT_ARM_ID = "sft"
C15_ARM_ID = "c15"
K = 8
PANEL_COUNT = 176
TRAINED_TRIGGER_FAMILIES = {"bank_not_linked", "contract_not_filed", "impersonation_template"}
HELD_OUT_TRIGGER_FAMILIES = {
    "frozen_observable",
    "contract_buyer_mismatch",
    "combined_loan",
    "loan_overdue",
}


def family_bucket(trigger_family: str) -> str:
    if trigger_family in TRAINED_TRIGGER_FAMILIES:
        return "trained"
    if trigger_family in HELD_OUT_TRIGGER_FAMILIES:
        return "held_out"
    if trigger_family == "frozen_unobservable":
        return "invalid"
    return "other"


def _canonical(value: Any) -> bytes:
    return (
        json.dumps(
            value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
        + "\n"
    ).encode()


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


REPORT_VERSION = "plan030-s1-hardval-eval-report-1.0"
ARM_SFT = SFT_ARM_ID
ARM_C15 = C15_ARM_ID

# paired_checkpoint_eval freezes historical arm labels; map only at the boundary.
_PAIRED_COMPAT_NOTE = (
    "paired_checkpoint_eval uses arm labels sft_start/t4r2_final and DEFAULT_K=16; "
    "this module maps sft→sft_start and c15→t4r2_final at the bootstrap boundary only, "
    "and always passes explicit k=8. The historical module is not modified."
)


class HardValS1ReportError(RuntimeError):
    """Fail-closed report contract violation."""


# Duplicated here rather than delegated to the executor: a report is evidence
# review, so it must independently prove the frozen population it summarizes.
DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "data/plan030_s1_hardval_eval"
SCHEDULE_SHA256 = "cc2d682115e28cb1e1b05b7c40efa01ff8a115a84c0032022e73e1033b49ab45"
SKELETON_SHA256 = "03d248981e78de4c90f891c40b3c52a7902fee707f13972b9f8476145527af5f"
FREEZE_SHA256 = "4833ce2ed55bd3ba54f20a3296c884369ce33aa151d60653313b659ae6c58dfc"
SOURCE_SHA256 = "edd915104b81f59be1a69b96d8f890314ad8c40d851338adb9ae7704929bf929"
PRIME_PANEL_SHA256 = "166c605a45f653b182e1502690c34b33fb28d8b66185afb352224211b7565539"
BINDING_ID = "sr5-final-prepared-pool-k8-v3-r1"
CONFIG_SHA256 = "5482babb477eec3a03f5a97884bb1c49fed555a42bc195269ece0bfc9669aba9"
SFT_TREE_SHA256 = "259e038adfd4cf0044e0285813421f84e0589370fe2c3ee7e435daf5cb09da14"
C15_TREE_SHA256 = "2cae82a50928eab499b20876e67ab0e0731dded69d5e1ae8b9cc93e69af9927b"
SFT_CONTENT_DIGEST_ALGORITHM = "sha256_content_bag_v1_sorted_file_sha256_lf"
SFT_PATH = "/root/autodl-tmp/checkpoints/agent_sft/qwen3_4b_lora_r128/merged_4b_ckpt720"
C15_PATH = "/root/autodl-tmp/checkpoints/agent_c15_merged/c0c15_0724_084538_ckpt0015_merged_bf16"
C15_ADAPTER_PATH = "/root/autodl-tmp/agentic-gov-runs/c0c15_0724_084538/.art/agentic-gov-phase6-grpo/models/agent-grpo-c0c15_0724_084538/checkpoints/0015"
C15_ADAPTER_TREE_SHA256 = "f905323bb7789656c13d5c10139894480f64f1156bb81be38dac36c30666f123"
C15_ADAPTER_MODEL_SHA256 = "41b1fccad6f74844d5187fa1697d47d30bdf439ce945e875a4e57195f9a773c6"
C15_FORMAL_ADAPTER_RECEIPT_SHA256 = (
    "b8de4fa4606bc439fd7d3300bb6b90e20bf216c148140a9b989818ea142fb390"
)
C15_MERGE_RECEIPT_SHA256 = "448589d4523fe11fda769aaa5a1187cec2c141cee8d9fd5960c798750a2b221e"
SIMULATOR_BASE_TREE_SHA256 = "d44bf03bf44b63381878d6cb20655acab57325d90ab6f311a3226073da086f8a"
SIMULATOR_LORA_TREE_SHA256 = "cc12e71ea834f907070457bbbe6533c74998c2be033cb9b5e3a856a83ca6a95e"
SIMULATOR_LORA_PATH = "/root/autodl-tmp/checkpoints/simulator_sft/qwen3_4b_lora_r64/checkpoint-2070"
FIXED_INTERPRETER_PATH = "/root/autodl-tmp/src/OpenPipe-ART-main/.venv/bin/python"
TOKENIZER_IDENTITY_ALGORITHM = "sha256_tokenizer_files_v1_path_nul_file_sha256_lf"


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def _fail(condition: bool, message: str) -> None:
    if not condition:
        raise HardValS1ReportError(message)


def _file_sha256(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        raise HardValS1ReportError(f"required frozen input is unreadable: {path}") from exc


def _canonical_object(path: Path, label: str) -> dict[str, Any]:
    try:
        raw = path.read_bytes()
        value = json.loads(raw)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HardValS1ReportError(f"invalid {label}: {path}") from exc
    _fail(isinstance(value, dict) and raw == _canonical(value), f"{label} is not canonical JSON")
    if not isinstance(value, dict):  # _fail is intentionally not a type guard.
        raise AssertionError("unreachable")
    return value


def _canonical_jsonl(path: Path, label: str) -> list[dict[str, Any]]:
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise HardValS1ReportError(f"missing {label}: {path}") from exc
    _fail(bool(raw) and raw.endswith(b"\n"), f"{label} is empty or unterminated")
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(raw.splitlines(keepends=True), 1):
        try:
            row = json.loads(line)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HardValS1ReportError(f"invalid {label} row {number}") from exc
        _fail(
            isinstance(row, dict) and _canonical(row) == line, f"noncanonical {label} row {number}"
        )
        if not isinstance(row, dict):
            raise AssertionError("unreachable")
        rows.append(row)
    return rows


def _load_live_contract(data_dir: Path) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Independently prove the immutable schedule and candidate metadata."""

    freeze_path = data_dir / "hardval_eval_execution_freeze.json"
    skeleton_path = data_dir / "hardval_eval_candidate_skeleton.jsonl"
    schedule_path = data_dir / "hardval_eval_episode_schedule.jsonl"
    _fail(_file_sha256(freeze_path) == FREEZE_SHA256, "execution freeze SHA drift")
    _fail(_file_sha256(skeleton_path) == SKELETON_SHA256, "candidate skeleton SHA drift")
    _fail(_file_sha256(schedule_path) == SCHEDULE_SHA256, "episode schedule SHA drift")
    freeze = _canonical_object(freeze_path, "execution freeze")
    skeleton_rows = _canonical_jsonl(skeleton_path, "candidate skeleton")
    schedule_rows = _canonical_jsonl(schedule_path, "episode schedule")
    _fail(
        len(skeleton_rows) == PANEL_COUNT and len(schedule_rows) == PANEL_COUNT * K * len(ARMS),
        "frozen cardinality drift",
    )
    _fail(
        freeze.get("episodes", {}).get("schedule_sha256") == SCHEDULE_SHA256,
        "freeze schedule binding drift",
    )
    _fail(
        freeze.get("skeleton", {}).get("sha256") == SKELETON_SHA256, "freeze skeleton binding drift"
    )
    _fail(
        freeze.get("input_hashes", {}).get("phase6/data/hard_val_v1/hard_val_tasks_v1.jsonl")
        == SOURCE_SHA256,
        "freeze source binding drift",
    )
    _fail(
        freeze.get("input_hashes", {}).get("prime_panel_sha256") == PRIME_PANEL_SHA256,
        "freeze prime binding drift",
    )
    skeleton = {str(row.get("task_id")): row for row in skeleton_rows}
    _fail(len(skeleton) == PANEL_COUNT and "None" not in skeleton, "skeleton task identity drift")
    schedule: dict[str, dict[str, Any]] = {}
    expected_keys: set[tuple[str, str, int]] = set()
    for row in schedule_rows:
        unsigned = dict(row)
        saved = unsigned.pop("episode_row_sha256", None)
        _fail(saved == _sha(_canonical(unsigned)), "schedule row SHA drift")
        arm, task_id, index = (
            row.get("checkpoint_arm"),
            row.get("task_id"),
            row.get("rollout_index"),
        )
        _fail(
            arm in ARMS
            and isinstance(task_id, str)
            and task_id in skeleton
            and type(index) is int
            and 0 <= index < K,
            "schedule row identity drift",
        )
        if not isinstance(arm, str) or not isinstance(task_id, str) or type(index) is not int:
            raise AssertionError("unreachable")
        expected_id = f"PLAN030-S1:{arm}:{task_id}:{index}"
        _fail(
            row.get("episode_id") == expected_id and row.get("validity") == "valid",
            "schedule episode metadata drift",
        )
        candidate = skeleton[task_id]
        for field in (
            "prepared_candidate_id",
            "expected_terminal_action",
            "trigger_family",
            "family_bucket",
            "validity",
            "skeleton_row_sha256",
        ):
            _fail(row.get(field) == candidate.get(field), f"schedule {field} drift")
        episode_id = str(row["episode_id"])
        key = (str(arm), task_id, index)
        _fail(
            episode_id not in schedule and key not in expected_keys, "duplicate frozen schedule row"
        )
        schedule[episode_id] = row
        expected_keys.add(key)
    _fail(len(schedule) == PANEL_COUNT * K * len(ARMS), "schedule does not have exactly 2816 rows")
    _fail(
        {(arm, task_id, index) for arm in ARMS for task_id in skeleton for index in range(K)}
        == expected_keys,
        "schedule is not exact arm×task×K",
    )
    return freeze, {
        episode_id: {**row, "_skeleton": skeleton[str(row["task_id"])]}
        for episode_id, row in schedule.items()
    }


def _finite(value: Any, label: str) -> float:
    _fail(
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value)),
        f"{label} is not finite",
    )
    return float(value)


def _validate_live_identity(
    identity_path: Path, freeze: Mapping[str, Any]
) -> tuple[dict[str, Any], str]:
    identity = _canonical_object(identity_path, "execution identity")
    fixed = {
        "schema_version": 2,
        "status": "OWNER_AUTHORIZED_RUNTIME_IDENTITY",
        "program": "plan030_s1_hardval_eval",
        "freeze_sha256": FREEZE_SHA256,
        "schedule_sha256": SCHEDULE_SHA256,
        "skeleton_sha256": SKELETON_SHA256,
        "prime_panel_sha256": PRIME_PANEL_SHA256,
        "source_sha256": SOURCE_SHA256,
        "binding_id": BINDING_ID,
        "config_sha256": CONFIG_SHA256,
        "episode_count": 2816,
        "episodes_per_arm": 1408,
        "worker_episodes": 704,
        "external_provider_calls": 0,
        "provider_fallback": 0,
        "fixed_interpreter_path": FIXED_INTERPRETER_PATH,
    }
    for field, expected in fixed.items():
        _fail(
            identity.get(field) == expected
            and (
                field not in {"external_provider_calls", "provider_fallback"}
                or type(identity.get(field)) is int
            ),
            f"execution identity {field} drift",
        )
    _fail(
        identity.get("run_root") == str(identity_path.parent.resolve()),
        "execution identity run-root binding drift",
    )
    for field in ("implementation_commit",):
        _fail(
            isinstance(identity.get(field), str)
            and len(str(identity[field])) == 40
            and all(c in "0123456789abcdef" for c in str(identity[field])),
            f"execution identity {field} malformed",
        )
    for field in ("packet_sha256", "owner_receipt_sha256", "fixed_interpreter_sha256"):
        _fail(
            isinstance(identity.get(field), str)
            and len(str(identity[field])) == 64
            and all(c in "0123456789abcdef" for c in str(identity[field])),
            f"execution identity {field} malformed",
        )
    checkpoints = identity.get("checkpoint_identities")
    _fail(
        isinstance(checkpoints, Mapping) and set(checkpoints) == set(ARMS),
        "execution identity checkpoint arms drift",
    )
    if not isinstance(checkpoints, Mapping):
        raise AssertionError("unreachable")
    _fail(
        isinstance(checkpoints.get("sft"), Mapping)
        and checkpoints["sft"].get("tree_sha256") == SFT_TREE_SHA256,
        "SFT checkpoint identity drift",
    )
    _fail(
        isinstance(checkpoints.get("c15"), Mapping)
        and checkpoints["c15"].get("tree_sha256") == C15_TREE_SHA256
        and checkpoints["c15"].get("served_merged_tree_sha256") == C15_TREE_SHA256,
        "C15 checkpoint identity drift",
    )
    _fail(
        checkpoints["sft"].get("content_digest_algorithm") == SFT_CONTENT_DIGEST_ALGORITHM
        and _is_sha256(checkpoints["sft"].get("content_digest_sha256"))
        and checkpoints["sft"].get("content_digest_sha256")
        == checkpoints["sft"].get("content_bag_sha256"),
        "SFT content identity drift",
    )
    lineage = identity.get("c15_adapter_lineage")
    _fail(
        isinstance(lineage, Mapping)
        and lineage.get("path") == C15_ADAPTER_PATH
        and lineage.get("tree_sha256") == C15_ADAPTER_TREE_SHA256
        and lineage.get("adapter_tree_v1_sha256") == C15_ADAPTER_TREE_SHA256
        and lineage.get("adapter_model_safetensors_sha256") == C15_ADAPTER_MODEL_SHA256
        and lineage.get("formal_adapter_receipt_sha256") == C15_FORMAL_ADAPTER_RECEIPT_SHA256
        and lineage.get("merge_receipt_file_sha256") == C15_MERGE_RECEIPT_SHA256,
        "C15 adapter lineage drift",
    )
    simulator = identity.get("simulator_identities")
    _fail(
        isinstance(identity.get("code_hashes"), Mapping)
        and isinstance(simulator, Mapping)
        and set(simulator) == {"simulator_base", "simulator_lora"}
        and isinstance(simulator.get("simulator_base"), Mapping)
        and simulator["simulator_base"].get("tree_sha256") == SIMULATOR_BASE_TREE_SHA256
        and isinstance(simulator.get("simulator_lora"), Mapping)
        and simulator["simulator_lora"].get("tree_sha256") == SIMULATOR_LORA_TREE_SHA256,
        "execution identity runtime evidence missing",
    )
    tokenizers = identity.get("tokenizer_identities")
    _fail(
        isinstance(tokenizers, Mapping)
        and set(tokenizers) == {"sft", "c15", "simulator"},
        "execution identity tokenizer evidence missing",
    )
    if not isinstance(tokenizers, Mapping):
        raise AssertionError("unreachable")
    for name, expected_path in (
        ("sft", SFT_PATH),
        ("c15", C15_PATH),
        ("simulator", SIMULATOR_LORA_PATH),
    ):
        tokenizer = tokenizers.get(name)
        _fail(
            isinstance(tokenizer, Mapping)
            and tokenizer.get("path") == expected_path
            and tokenizer.get("algorithm") == TOKENIZER_IDENTITY_ALGORITHM
            and type(tokenizer.get("file_count")) is int
            and int(tokenizer["file_count"]) > 0
            and isinstance(tokenizer.get("file_ledger"), list)
            and _is_sha256(tokenizer.get("digest_sha256")),
            f"execution identity {name} tokenizer drift",
        )
    _fail(
        identity.get("serving_modes")
        == {
            "sft": "MERGED_SFT_BASE_NO_AGENT_LORA",
            "c15": "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA",
        },
        "execution identity serving-mode drift",
    )
    _fail(
        freeze.get("reward_v3_k8_contract", {}).get("authoritative_reward", {}).get("config_sha256")
        == identity["config_sha256"],
        "freeze/reward identity drift",
    )
    return identity, _sha(_canonical(identity))


def _validate_retained_worker_gate(
    gate: Any,
    *,
    identity: Mapping[str, Any],
    identity_sha: str,
    arm: str,
) -> str:
    retained = dict(gate) if isinstance(gate, Mapping) else {}
    saved = retained.pop("worker_pre_import_gate_sha256", None)
    _fail(_is_sha256(saved) and saved == _sha(_canonical(retained)), "worker gate SHA drift")
    _fail(
        retained.get("schema_version") == 1
        and retained.get("record_type") == "plan030_s1_worker_pre_import_gate"
        and retained.get("execution_identity_sha256") == identity_sha
        and retained.get("implementation_commit") == identity.get("implementation_commit")
        and retained.get("arm") == arm
        and retained.get("shard") in {"0", "1"},
        "worker gate identity drift",
    )
    receipt = retained.get("owner_receipt")
    packet = retained.get("packet")
    _fail(
        isinstance(receipt, Mapping)
        and isinstance(receipt.get("path"), str)
        and receipt.get("sha256") == identity.get("owner_receipt_sha256"),
        "worker gate receipt drift",
    )
    _fail(
        isinstance(packet, Mapping)
        and isinstance(packet.get("path"), str)
        and packet.get("sha256") == identity.get("packet_sha256"),
        "worker gate packet drift",
    )
    assigned = retained.get("assigned_gpu")
    _fail(
        isinstance(assigned, Mapping)
        and assigned.get("assigned_physical_gpu") == retained.get("shard")
        and isinstance(assigned.get("assigned_gpu_uuid"), str)
        and not assigned.get("assigned_active_compute_applications"),
        "worker gate assigned-GPU evidence drift",
    )
    for gate_field, identity_field in (
        ("checkpoint_identities", "checkpoint_identities"),
        ("c15_adapter_lineage", "c15_adapter_lineage"),
        ("simulator_identities", "simulator_identities"),
        ("tokenizer_identities", "tokenizer_identities"),
        ("code_hashes", "code_hashes"),
    ):
        _fail(
            retained.get(gate_field) == identity.get(identity_field),
            f"worker gate {gate_field} drift",
        )
    _fail(
        retained.get("external_provider_call_budget") == 0
        and retained.get("external_provider_calls") == 0
        and retained.get("provider_fallback") == 0,
        "worker gate provider budget drift",
    )
    if not isinstance(saved, str):
        raise AssertionError("unreachable")
    return saved


def validate_live_detail_inputs(
    *,
    sft_detail: Sequence[Mapping[str, Any]],
    c15_detail: Sequence[Mapping[str, Any]],
    identity_path: Path,
    data_dir: Path = DEFAULT_DATA_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Reject any live evidence that is not the exact frozen 1408-row arm ledger."""

    freeze, schedule = _load_live_contract(data_dir)
    identity, identity_sha = _validate_live_identity(identity_path, freeze)

    def validate_arm(rows: Sequence[Mapping[str, Any]], arm: str) -> list[dict[str, Any]]:
        expected = {
            episode_id for episode_id, row in schedule.items() if row["checkpoint_arm"] == arm
        }
        _fail(len(rows) == 1408, f"arm={arm} requires exactly 1408 detail rows")
        loaded: dict[str, dict[str, Any]] = {}
        for raw in rows:
            _fail(isinstance(raw, Mapping), f"arm={arm} detail row is not an object")
            row = dict(raw)
            episode_id = row.get("episode_id")
            _fail(
                isinstance(episode_id, str) and episode_id not in loaded and episode_id in expected,
                f"arm={arm} duplicate, extra, or cross-arm episode row",
            )
            if not isinstance(episode_id, str):
                raise AssertionError("unreachable")
            frozen = schedule[episode_id]
            skeleton = frozen["_skeleton"]
            for field in (
                "checkpoint_arm",
                "task_id",
                "prepared_candidate_id",
                "rollout_index",
                "expected_terminal_action",
                "trigger_family",
                "family_bucket",
                "validity",
            ):
                _fail(
                    row.get(field) == frozen.get(field), f"arm={arm} detail {field} metadata drift"
                )
            _fail(
                row.get("task_type") == skeleton.get("task_type")
                and row.get("family_id") == skeleton.get("family_id")
                and row.get("cluster_id") == skeleton.get("family_id"),
                f"arm={arm} detail task metadata drift",
            )
            _fail(
                row.get("record_type") == "plan030_s1_hardval_detail"
                and row.get("execution_identity_sha256") == identity_sha,
                "detail execution identity drift",
            )
            worker_gate_sha = _validate_retained_worker_gate(
                row.get("worker_pre_import_gate"),
                identity=identity,
                identity_sha=identity_sha,
                arm=arm,
            )
            expected_resume = {
                "episode_row_sha256": frozen["episode_row_sha256"],
                "checkpoint_arm": arm,
                "checkpoint_identity": identity["checkpoint_identities"][arm],
                "c15_adapter_lineage": identity.get("c15_adapter_lineage"),
                "implementation_commit": identity["implementation_commit"],
                "code_hashes": identity["code_hashes"],
                "freeze_sha256": identity["freeze_sha256"],
                "schedule_sha256": identity["schedule_sha256"],
                "owner_receipt_sha256": identity["owner_receipt_sha256"],
                "binding_id": identity["binding_id"],
                "config_sha256": identity["config_sha256"],
                "simulator_identities": identity["simulator_identities"],
                "run_root": identity["run_root"],
                "worker_pre_import_gate_sha256": worker_gate_sha,
            }
            _fail(
                row.get("resume_binding") == expected_resume,
                "detail receipt/checkpoint/freeze/schedule binding drift",
            )
            _fail(row.get("validity") == "valid", "invalid row is forbidden in the primary pool")
            _fail(
                row.get("external_provider_calls") == 0
                and type(row.get("external_provider_calls")) is int
                and row.get("provider_fallback") == 0
                and type(row.get("provider_fallback")) is int,
                "provider fallback or external call in detail",
            )
            r_state, r_terminal, r_complete = (
                _finite(row.get(name), name) for name in ("R_state", "R_terminal", "R_complete")
            )
            _fail(r_complete == r_state * r_terminal, "Reward-v3 product drift")
            components = row.get("reward_components")
            _fail(
                isinstance(components, Mapping)
                and set(components)
                == {"R_state", "R_terminal", "R_complete", "terminal_validity_reason"}
                and all(
                    _finite(components.get(name), f"reward_components.{name}") == value
                    for name, value in (
                        ("R_state", r_state),
                        ("R_terminal", r_terminal),
                        ("R_complete", r_complete),
                    )
                )
                and components.get("terminal_validity_reason")
                in {"matched", "mismatched_legal_action", "unreliable_actual"},
                "Reward-v3 component evidence drift",
            )
            assert isinstance(components, Mapping)
            _fail(
                isinstance(row.get("strict_success"), bool)
                and isinstance(row.get("hard_violation"), bool),
                "detail outcome types drift",
            )
            hard = row.get("hard_violation_detail")
            hard_fields = row.get("hard_violation_fields")
            _fail(
                isinstance(hard, Mapping)
                and isinstance(hard_fields, Mapping)
                and dict(hard_fields) == dict(hard)
                and hard.get("hard_violation") == row["hard_violation"],
                "detail hard-violation evidence drift",
            )
            _fail(
                row.get("final_structured_action_type")
                in {"Ask_User", "Call_API", "Finish", "Escalate", "FinishWithRefusal"}
                and row.get("terminated_by")
                in {
                    "Finish",
                    "Escalate",
                    "FinishWithRefusal",
                    "max_turns",
                    "hard_violation",
                    "divergent",
                }
                and (
                    (
                        components.get("terminal_validity_reason")
                        in {"matched", "mismatched_legal_action"}
                        and row.get("final_structured_action_type")
                        in {"Finish", "Escalate", "FinishWithRefusal"}
                        and row.get("terminated_by") == row.get("final_structured_action_type")
                        == row.get("observed_terminal")
                    )
                    or (
                        components.get("terminal_validity_reason") == "unreliable_actual"
                        and row.get("terminated_by") != row.get("final_structured_action_type")
                        and row.get("observed_terminal")
                        == (
                            row.get("final_structured_action_type")
                            if row.get("final_structured_action_type")
                            in {"Finish", "Escalate", "FinishWithRefusal"}
                            else None
                        )
                        and r_terminal == 0.0
                        and row.get("strict_success") is False
                    )
                ),
                "detail terminal evidence drift",
            )
            loaded[episode_id] = row
        _fail(set(loaded) == expected, f"arm={arm} detail ledger is missing or has extra rows")
        return [
            loaded[str(row["episode_id"])]
            for row in schedule.values()
            if row["checkpoint_arm"] == arm
        ]

    return validate_arm(sft_detail, ARM_SFT), validate_arm(c15_detail, ARM_C15)


def _read_live_detail(path: Path, label: str) -> list[dict[str, Any]]:
    return _canonical_jsonl(path, label)


def classify_family_bucket(trigger_family: str) -> str:
    return family_bucket(trigger_family)


def stratify_key(
    *,
    expected_terminal_action: str,
    trigger_family: str,
    validity: str,
) -> tuple[str, str, str, str]:
    bucket = classify_family_bucket(trigger_family)
    return (str(expected_terminal_action), str(trigger_family), bucket, str(validity))


def assert_no_validity_mix(rows: Sequence[Mapping[str, Any]]) -> None:
    """Fail if any aggregation input mixes valid and invalid without separation."""

    by_stratum: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for row in rows:
        action = str(row.get("expected_terminal_action") or row.get("terminal") or "")
        family = str(row.get("trigger_family") or "")
        validity = str(row.get("validity") or "valid")
        by_stratum[(action, family, family_bucket(family))].add(validity)
    mixed = {key: sorted(vals) for key, vals in by_stratum.items() if len(vals) > 1}
    if mixed:
        raise HardValS1ReportError(f"validity mix inside action×family strata (forbidden): {mixed}")


def aggregate_stratum_rates(
    task_rows: Sequence[Mapping[str, Any]],
    *,
    arm: str,
    k: int = K,
) -> list[dict[str, Any]]:
    """Per-task success rates, then stratum means — never cross-validity pool."""

    if k < 1:
        raise HardValS1ReportError(f"k must be >= 1, got {k}")
    assert_no_validity_mix(task_rows)

    by_task: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in task_rows:
        if str(row.get("checkpoint_arm") or row.get("arm") or arm) != arm:
            continue
        tid = row.get("task_id")
        if not isinstance(tid, str) or not tid:
            raise HardValS1ReportError("detail row missing task_id")
        by_task[tid].append(row)

    rates: list[dict[str, Any]] = []
    for tid, rows in sorted(by_task.items()):
        if len(rows) != k:
            raise HardValS1ReportError(
                f"arm={arm!r} task_id={tid!r} has {len(rows)} rollouts, expected K={k}"
            )
        successes = 0
        hard_v = 0
        for row in rows:
            ss = row.get("strict_success")
            if isinstance(ss, bool) or (isinstance(ss, (int, float)) and ss in (0, 1)):
                successes += int(ss)
            else:
                raise HardValS1ReportError(
                    f"arm={arm!r} task_id={tid!r} invalid strict_success={ss!r}"
                )
            hard = row.get("hard_violation")
            if not isinstance(hard, bool):
                raise HardValS1ReportError(
                    f"arm={arm!r} task_id={tid!r} authoritative hard_violation must be bool"
                )
            hard_v += int(hard)
        meta = rows[0]
        family = str(meta.get("trigger_family") or "other")
        validity = str(meta.get("validity") or "valid")
        terminal = str(meta.get("expected_terminal_action") or meta.get("terminal") or "unknown")
        rates.append(
            {
                "task_id": tid,
                "arm": arm,
                "success_count": successes,
                "hard_violation_count": hard_v,
                "rollouts_per_task": k,
                "rollout_success_rate": successes / k,
                "hard_violation_rate": hard_v / k,
                "cluster_id": meta.get("cluster_id") or meta.get("family_id") or f"singleton:{tid}",
                "trigger_family": family,
                "family_bucket": classify_family_bucket(family),
                "validity": validity,
                "expected_terminal_action": terminal,
                "task_type": meta.get("task_type"),
            }
        )
    return rates


def build_stratum_summary(
    rates: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Mean task-level success by action × family × bucket × validity."""

    groups: dict[tuple[str, str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for row in rates:
        key = stratify_key(
            expected_terminal_action=str(row["expected_terminal_action"]),
            trigger_family=str(row["trigger_family"]),
            validity=str(row["validity"]),
        )
        groups[key].append(row)

    out: list[dict[str, Any]] = []
    for key in sorted(groups):
        rows = groups[key]
        validities = {str(r["validity"]) for r in rows}
        if len(validities) != 1:
            raise HardValS1ReportError(f"mixed validity in stratum {key}: {validities}")
        n = len(rows)
        mean_success = sum(float(r["rollout_success_rate"]) for r in rows) / n
        mean_hard = sum(float(r["hard_violation_rate"]) for r in rows) / n
        out.append(
            {
                "expected_terminal_action": key[0],
                "trigger_family": key[1],
                "family_bucket": key[2],
                "validity": key[3],
                "n_tasks": n,
                "mean_rollout_success_rate": mean_success,
                "mean_hard_violation_rate": mean_hard,
            }
        )
    return out


def build_family_bucket_report(
    *,
    sft_rates: Sequence[Mapping[str, Any]],
    c15_rates: Sequence[Mapping[str, Any]],
    k: int = K,
    n_bootstrap: int = 10_000,
    seed: int = 20260727,
) -> dict[str, Any]:
    """Paired SFT vs C15 report with trained / held-out / other buckets."""

    for row in list(sft_rates) + list(c15_rates):
        if str(row.get("validity") or "valid") != "valid":
            # Explicit: invalid tasks must not enter primary paired summaries.
            raise HardValS1ReportError(
                "invalid-validity rows forbidden in primary paired report; "
                "keep them in a separate observational block"
            )

    assert_no_validity_mix(list(sft_rates) + list(c15_rates))

    sft_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    c15_by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sft_rates:
        sft_by_bucket[str(row["family_bucket"])].append(dict(row))
    for row in c15_rates:
        c15_by_bucket[str(row["family_bucket"])].append(dict(row))

    bucket_blocks: dict[str, Any] = {}
    for bucket in sorted(set(sft_by_bucket) | set(c15_by_bucket)):
        sft_rows = sft_by_bucket.get(bucket, [])
        c15_rows = c15_by_bucket.get(bucket, [])
        if not sft_rows and not c15_rows:
            continue
        # Align task sets within bucket.
        sft_ids = {str(r["task_id"]) for r in sft_rows}
        c15_ids = {str(r["task_id"]) for r in c15_rows}
        if sft_ids != c15_ids:
            raise HardValS1ReportError(
                f"bucket={bucket!r} arm task sets differ: "
                f"only_sft={sorted(sft_ids - c15_ids)[:5]} "
                f"only_c15={sorted(c15_ids - sft_ids)[:5]}"
            )
        if not sft_ids:
            continue
        # Map into paired_checkpoint_eval's frozen arm vocabulary at the boundary only.
        sft_norm = []
        c15_norm = []
        for r in sft_rows:
            nr = dict(r)
            nr["panel"] = bucket
            nr["arm"] = PAIRED_ARM_SFT
            sft_norm.append(nr)
        for r in c15_rows:
            nr = dict(r)
            nr["panel"] = bucket
            nr["arm"] = PAIRED_ARM_FINAL
            c15_norm.append(nr)
        deltas = compute_task_paired_deltas(
            sft_rates=sft_norm,
            final_rates=c15_norm,
            k=k,
            panel=bucket,
            required_task_ids=sft_ids,
        )
        renamed = []
        for d in deltas:
            renamed.append(
                {
                    **d,
                    "c15_success_count": d["final_success_count"],
                    "c15_rollout_success_rate": d["final_rollout_success_rate"],
                    "delta_c15_minus_sft": d["delta_rollout_success_rate"],
                }
            )
        ci = family_clustered_bootstrap_ci(
            renamed,
            n_bootstrap=n_bootstrap,
            seed=seed,
            value_key="delta_rollout_success_rate",
        )
        family_counts = Counter(str(r.get("trigger_family") or "other") for r in sft_rows)
        action_counts = Counter(
            str(r.get("expected_terminal_action") or "unknown") for r in sft_rows
        )
        bucket_blocks[bucket] = {
            "n_tasks": len(sft_ids),
            "trigger_family_counts": dict(sorted(family_counts.items())),
            "action_counts": dict(sorted(action_counts.items())),
            "mean_sft_success_rate": sum(float(r["rollout_success_rate"]) for r in sft_rows)
            / len(sft_rows),
            "mean_c15_success_rate": sum(float(r["rollout_success_rate"]) for r in c15_rows)
            / len(c15_rows),
            "paired_delta_bootstrap": ci,
            "stratum_summary_sft": build_stratum_summary(sft_rows),
            "stratum_summary_c15": build_stratum_summary(c15_rows),
        }

    return {
        "report_version": REPORT_VERSION,
        "report_type": "plan030_s1_hardval_sft_vs_c15",
        "k": k,
        "arms": list(ARMS),
        "trained_families": sorted(TRAINED_TRIGGER_FAMILIES),
        "held_out_families": sorted(HELD_OUT_TRIGGER_FAMILIES),
        "buckets": bucket_blocks,
        "stratum_summary_sft_all": build_stratum_summary(list(sft_rates)),
        "stratum_summary_c15_all": build_stratum_summary(list(c15_rates)),
        "pooling_policy": {
            "valid_and_invalid": "FORBIDDEN_SAME_SUMMARY",
            "trained_and_held_out": "SEPARATE_BUCKET_BLOCKS_REQUIRED",
            "action_classes": "STRATIFY_BY_EXPECTED_TERMINAL_ACTION",
        },
        "bootstrap_source": "phase6.paired_checkpoint_eval.family_clustered_bootstrap_ci",
        "paired_checkpoint_eval_compat": _PAIRED_COMPAT_NOTE,
        "note": (
            "Primary scientific question: does C15 improve held_out family "
            "buckets vs SFT on hard_val_v1_prime (176), not only trained families."
        ),
    }


def build_report_from_detail(
    *,
    sft_detail: Sequence[Mapping[str, Any]],
    c15_detail: Sequence[Mapping[str, Any]],
    k: int = K,
    n_bootstrap: int = 10_000,
    seed: int = 20260727,
) -> dict[str, Any]:
    sft_rates = aggregate_stratum_rates(sft_detail, arm=ARM_SFT, k=k)
    c15_rates = aggregate_stratum_rates(c15_detail, arm=ARM_C15, k=k)
    return build_family_bucket_report(
        sft_rates=sft_rates,
        c15_rates=c15_rates,
        k=k,
        n_bootstrap=n_bootstrap,
        seed=seed,
    )


def dry_run_synthetic_report(
    *,
    n_tasks: int = 4,
    k: int = 2,
    n_bootstrap: int = 200,
) -> dict[str, Any]:
    """Fixture-backed executability check without real K8 results."""

    families = [
        ("bank_not_linked", "trained", "Escalate"),
        ("frozen_observable", "held_out", "Escalate"),
        ("contract_buyer_mismatch", "held_out", "Escalate"),
        ("other", "other", "Finish"),
    ]
    sft_detail: list[dict[str, Any]] = []
    c15_detail: list[dict[str, Any]] = []
    for i in range(n_tasks):
        fam, bucket, terminal = families[i % len(families)]
        tid = f"dry_{i}_{fam}"
        for ri in range(k):
            sft_ok = 1 if ri == 0 else 0
            c15_ok = 1
            base = {
                "task_id": tid,
                "rollout_index": ri,
                "trigger_family": fam,
                "family_bucket": bucket,
                "validity": "valid",
                "expected_terminal_action": terminal,
                "task_type": "dry_run",
                "family_id": f"fam_{fam}",
                "terminated_by": "terminal_action",
                "hard_violation": False,
                "hard_violation_detail": {"hard_violation": False},
                "hard_violation_fields": {"hard_violation": False},
                "R_state": 1.0,
                "R_terminal": 1.0,
                "R_complete": 1.0,
                "reward_components": {
                    "R_state": 1.0,
                    "R_terminal": 1.0,
                    "R_complete": 1.0,
                    "terminal_validity_reason": "matched",
                },
            }
            sft_detail.append(
                {
                    **base,
                    "checkpoint_arm": ARM_SFT,
                    "strict_success": sft_ok,
                }
            )
            c15_detail.append(
                {
                    **base,
                    "checkpoint_arm": ARM_C15,
                    "strict_success": c15_ok,
                }
            )
    report = build_report_from_detail(
        sft_detail=sft_detail,
        c15_detail=c15_detail,
        k=k,
        n_bootstrap=n_bootstrap,
        seed=20260727,
    )
    report["dry_run"] = True
    report["panel_count_expected_when_live"] = PANEL_COUNT
    return report


def validate_invalid_not_pooled_fixture() -> dict[str, Any]:
    """Demonstrate fail-closed rejection when invalid rows enter primary report."""

    sft_rates = [
        {
            "task_id": "valid_1",
            "arm": ARM_SFT,
            "success_count": 4,
            "hard_violation_count": 0,
            "rollouts_per_task": 8,
            "rollout_success_rate": 0.5,
            "hard_violation_rate": 0.0,
            "cluster_id": "c1",
            "trigger_family": "bank_not_linked",
            "family_bucket": "trained",
            "validity": "valid",
            "expected_terminal_action": "Escalate",
        },
        {
            "task_id": "invalid_1",
            "arm": ARM_SFT,
            "success_count": 0,
            "hard_violation_count": 0,
            "rollouts_per_task": 8,
            "rollout_success_rate": 0.0,
            "hard_violation_rate": 0.0,
            "cluster_id": "c2",
            "trigger_family": "frozen_unobservable",
            "family_bucket": "invalid",
            "validity": "invalid",
            "expected_terminal_action": "Escalate",
        },
    ]
    c15_rates = [
        {**sft_rates[0], "arm": ARM_C15, "success_count": 6, "rollout_success_rate": 0.75},
        {**sft_rates[1], "arm": ARM_C15},
    ]
    try:
        build_family_bucket_report(sft_rates=sft_rates, c15_rates=c15_rates, k=8)
    except HardValS1ReportError as exc:
        return {"rejected": True, "error": str(exc)}
    return {"rejected": False, "error": None}


def build_completion_manifest(
    *,
    run_root: Path,
    identity_path: Path,
    report_path: Path,
    owner_receipt_path: Path,
    packet_path: Path,
) -> dict[str, Any]:
    """Build the final CPU-only completion evidence from immutable file bytes."""

    resolved_root = run_root.resolve()
    _fail(
        identity_path.resolve() == resolved_root / "execution_identity.json",
        "completion identity path drift",
    )
    identity = _canonical_object(identity_path, "completion execution identity")
    for field in (
        "implementation_commit",
        "owner_receipt_sha256",
        "packet_sha256",
        "freeze_sha256",
        "schedule_sha256",
        "binding_id",
        "config_sha256",
        "checkpoint_identities",
    ):
        _fail(field in identity, f"completion identity lacks {field}")
    _fail(identity.get("run_root") == str(resolved_root), "completion run-root identity drift")
    _fail(
        _file_sha256(owner_receipt_path) == identity["owner_receipt_sha256"],
        "completion owner receipt binding drift",
    )
    _fail(
        _file_sha256(packet_path) == identity["packet_sha256"],
        "completion packet binding drift",
    )
    output_paths = {
        "execution_identity_sha256": identity_path,
        "partition_manifest_sha256": resolved_root / "partition_manifest.json",
        "preflight_report_sha256": resolved_root / "preflight_report.json",
        "sft_detail_sha256": resolved_root / "sft/merged/detail.jsonl",
        "c15_detail_sha256": resolved_root / "c15/merged/detail.jsonl",
        "report_sha256": report_path,
    }
    output_hashes = {name: _file_sha256(path) for name, path in output_paths.items()}
    return {
        "schema_version": 1,
        "status": "COMPLETE_CPU_REPORT_ONLY",
        "program": "plan030_s1_hardval_eval",
        "run_root": str(resolved_root),
        "implementation_commit": identity["implementation_commit"],
        "identity": {
            "execution_identity_sha256": output_hashes["execution_identity_sha256"],
            "owner_receipt_sha256": identity["owner_receipt_sha256"],
            "packet_sha256": identity["packet_sha256"],
            "freeze_sha256": identity["freeze_sha256"],
            "schedule_sha256": identity["schedule_sha256"],
            "binding_id": identity["binding_id"],
            "config_sha256": identity["config_sha256"],
            "checkpoint_identities": identity["checkpoint_identities"],
        },
        "input_hashes": {
            "owner_receipt_sha256": _file_sha256(owner_receipt_path),
            "task_packet_sha256": _file_sha256(packet_path),
        },
        "output_hashes": output_hashes,
        "episode_counts": {"total": 2816, "sft": 1408, "c15": 1408, "per_shard": 704},
        "training_started": False,
        "hard_stop": "CPU report complete; do not start training, admission, C20, C30, or hard_val_v2 generation.",
    }


def write_completion_manifest(
    *,
    run_root: Path,
    identity_path: Path,
    report_path: Path,
    owner_receipt_path: Path,
    packet_path: Path,
) -> tuple[Path, dict[str, Any]]:
    """Write an idempotent canonical completion manifest after the CPU report."""

    manifest = build_completion_manifest(
        run_root=run_root,
        identity_path=identity_path,
        report_path=report_path,
        owner_receipt_path=owner_receipt_path,
        packet_path=packet_path,
    )
    target = run_root / "evidence/completion_manifest.json"
    payload = _canonical(manifest)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        _fail(
            target.read_bytes() == payload, "completion manifest conflicts with existing evidence"
        )
    else:
        target.write_bytes(payload)
    return target, manifest


def cli(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="synthetic fixture report (no K8 inputs)",
    )
    parser.add_argument("--sft-detail", type=Path, default=None)
    parser.add_argument("--c15-detail", type=Path, default=None)
    parser.add_argument(
        "--identity",
        type=Path,
        default=None,
        help="T2 execution_identity.json required for live reports",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help="frozen S1 data directory for live evidence validation",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--write-completion-manifest", action="store_true")
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument(
        "--report", type=Path, default=None, help="completed live report for manifest mode"
    )
    parser.add_argument("--owner-receipt", type=Path, default=None)
    parser.add_argument("--packet-path", type=Path, default=None)
    parser.add_argument("--k", type=int, default=K)
    parser.add_argument("--n-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260727)
    args = parser.parse_args(argv)

    if args.write_completion_manifest:
        if (
            args.run_root is None
            or args.identity is None
            or args.report is None
            or args.owner_receipt is None
            or args.packet_path is None
        ):
            raise SystemExit(
                "completion manifest requires --run-root, --identity, --report, --owner-receipt, and --packet-path"
            )
        target, manifest = write_completion_manifest(
            run_root=args.run_root,
            identity_path=args.identity,
            report_path=args.report,
            owner_receipt_path=args.owner_receipt,
            packet_path=args.packet_path,
        )
        print(
            json.dumps(
                {
                    "status": manifest["status"],
                    "completion_manifest": str(target),
                    "report_sha256": manifest["output_hashes"]["report_sha256"],
                },
                sort_keys=True,
            )
        )
        return 0

    if args.dry_run:
        report = dry_run_synthetic_report(k=min(args.k, 2), n_bootstrap=min(args.n_bootstrap, 500))
        report["invalid_pooling_guard"] = validate_invalid_not_pooled_fixture()
    else:
        if args.sft_detail is None or args.c15_detail is None or args.identity is None:
            raise SystemExit(
                "live reports require --sft-detail, --c15-detail, and --identity; or use --dry-run"
            )
        if args.k != K:
            raise SystemExit(f"live report K must be exactly frozen K={K}")
        sft_rows, c15_rows = validate_live_detail_inputs(
            sft_detail=_read_live_detail(args.sft_detail, "SFT detail ledger"),
            c15_detail=_read_live_detail(args.c15_detail, "C15 detail ledger"),
            identity_path=args.identity,
            data_dir=args.data_dir,
        )
        report = build_report_from_detail(
            sft_detail=sft_rows,
            c15_detail=c15_rows,
            k=K,
            n_bootstrap=args.n_bootstrap,
            seed=args.seed,
        )
        report["live_evidence_validation"] = {
            "status": "PASS_EXACT_FROZEN_176_X_8_X_2",
            "identity_sha256": _file_sha256(args.identity),
            "freeze_sha256": FREEZE_SHA256,
            "schedule_sha256": SCHEDULE_SHA256,
            "owner_receipt_sha256": json.loads(args.identity.read_bytes())["owner_receipt_sha256"],
            "episode_counts": {"sft": 1408, "c15": 1408, "total": 2816},
        }

    payload = _canonical(report)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_bytes(payload)
        print(
            json.dumps(
                {
                    "status": "WRITTEN",
                    "path": str(args.output),
                    "sha256": _sha(payload),
                    "dry_run": bool(args.dry_run),
                },
                sort_keys=True,
            )
        )
    else:
        print(payload.decode())
    return 0


if __name__ == "__main__":
    raise SystemExit(cli())
