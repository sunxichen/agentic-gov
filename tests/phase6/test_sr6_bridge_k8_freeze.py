"""CPU-only checks for Bridge L1 K8 freeze, partition, and 6+6 selection."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
from phase6.sr5_final_reward_v3_k8_runtime import EXPECTED_BINDING_ID, EXPECTED_CONFIG_SHA256
from phase6.sr6_bridge_k8_analyze import (
    GRADIENT,
    MONITORING,
    NON_GRADIENT,
    UNKNOWN,
    BridgeK8AnalyzeError,
    select_target_6_plus_6,
)
from phase6.sr6_bridge_k8_freeze import (
    C15_CHECKPOINT_CONTENT_SHA256,
    CANDIDATE_COUNT,
    EPISODE_COUNT,
    EXPECTED_ACTIONS,
    EXPECTED_MERGED_AGENT_TREE_SHA256,
    WORKER_EPISODES,
    BridgeK8FreezeError,
    build_freeze_artifacts,
    deterministic_two_worker_partition,
    load_accepted_live_records,
    load_bridge_freeze_contract,
    write_freeze,
)

from phase6 import sr6_bridge_k8_executor as bridge_executor

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_live_generation_is_complete_24_of_24() -> None:
    accepted, meta = load_accepted_live_records()
    assert len(accepted) == 24
    assert dict(Counter(row["expected_terminal_action"] for row in accepted)) == EXPECTED_ACTIONS
    assert meta["generation_summary"]["accepted_count"] == 24
    assert meta["generation_summary"]["rejected_count"] == 0
    assert meta["generation_summary"]["actual_provider_attempt_count"] == 24


def test_build_freeze_artifacts_shape_and_pins() -> None:
    payload = build_freeze_artifacts()
    skeleton = payload["skeleton"]
    schedule = payload["schedule"]
    freeze = payload["freeze"]
    assert len(skeleton) == CANDIDATE_COUNT
    assert len(schedule) == EPISODE_COUNT
    assert dict(Counter(row["expected_terminal_action"] for row in skeleton)) == EXPECTED_ACTIONS
    assert all(row["structural_level"] == "L1" for row in skeleton)
    assert all(row["task_type"] != "withdrawal_for_purchase" for row in skeleton)
    assert all(row["source"] == "bridge_l1_c1_live_generation" for row in skeleton)
    assert freeze["c15_identity"]["final_checkpoint_content_sha256"] == C15_CHECKPOINT_CONTENT_SHA256
    assert freeze["c15_identity"]["merged_agent_tree_sha256"] == EXPECTED_MERGED_AGENT_TREE_SHA256
    assert freeze["c15_identity"]["serving_mode"] == "ONE_TIME_OFFLINE_MERGED_FULL_BF16_NO_ENABLE_LORA"
    assert freeze["reward_v3_k8_contract"]["authoritative_reward"]["binding_id"] == EXPECTED_BINDING_ID
    assert freeze["reward_v3_k8_contract"]["authoritative_reward"]["config_sha256"] == EXPECTED_CONFIG_SHA256
    assert freeze["episodes"]["partition"]["worker_episodes"] == WORKER_EPISODES
    assert freeze["authorization_boundary"]["training"] is False
    assert freeze["authorization_boundary"]["final_holdout_accessed"] is False
    # schedule bijection
    keys = {(row["prepared_candidate_id"], row["rollout_index"]) for row in schedule}
    assert len(keys) == EPISODE_COUNT
    assert all(0 <= row["rollout_index"] < 8 for row in schedule)


def test_write_validate_and_partition(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    evidence_dir = tmp_path / "evidence"
    hashes = write_freeze(data_dir, evidence_dir)
    assert set(hashes) == {
        "data/bridge_k8_candidate_skeleton.jsonl",
        "data/bridge_k8_episode_schedule.jsonl",
        "data/bridge_k8_execution_freeze.json",
        "evidence/cpu_freeze_receipt.json",
    }
    contract = load_bridge_freeze_contract(
        data_dir / "bridge_k8_execution_freeze.json",
        data_dir / "bridge_k8_candidate_skeleton.jsonl",
        data_dir / "bridge_k8_episode_schedule.jsonl",
    )
    assert contract.binding_id == EXPECTED_BINDING_ID
    assert contract.config_sha256 == EXPECTED_CONFIG_SHA256
    assert len(contract.skeleton) == 24
    assert len(contract.schedule) == 192
    partition = deterministic_two_worker_partition(contract)
    assert len(partition["0"]) == 96
    assert len(partition["1"]) == 96
    assert set(partition["0"]).isdisjoint(partition["1"])
    with pytest.raises(BridgeK8FreezeError, match="refusing to overwrite"):
        write_freeze(data_dir, evidence_dir)


def test_select_target_6_plus_6_pass_and_fail_closed() -> None:
    def row(action: str, score: int, idx: int) -> dict:
        return {
            "prepared_candidate_id": f"bridge-l1:t{action[0]}{idx}",
            "task_id": f"t{action[0]}{idx}",
            "expected_terminal_action": action,
            "task_type": "loan_repayment_query",
            "family_id": f"fam{idx}",
            "r_complete_one_count": score,
            "classification": GRADIENT if 2 <= score <= 6 else NON_GRADIENT,
        }

    good = {
        "candidates": [
            *[row("Escalate", 2 + (i % 5), i) for i in range(8)],
            *[row("FinishWithRefusal", 3 + (i % 4), i) for i in range(7)],
            {
                "prepared_candidate_id": "bridge-l1:hard",
                "task_id": "hard",
                "expected_terminal_action": "Escalate",
                "task_type": "loan_repayment_query",
                "family_id": "famx",
                "r_complete_one_count": 0,
                "classification": NON_GRADIENT,
            },
            {
                "prepared_candidate_id": "bridge-l1:easy",
                "task_id": "easy",
                "expected_terminal_action": "FinishWithRefusal",
                "task_type": "loan_repayment_query",
                "family_id": "famy",
                "r_complete_one_count": 8,
                "classification": MONITORING,
            },
            {
                "prepared_candidate_id": "bridge-l1:inc",
                "task_id": "inc",
                "expected_terminal_action": "Escalate",
                "task_type": "loan_repayment_query",
                "family_id": "famz",
                "r_complete_one_count": None,
                "classification": UNKNOWN,
            },
        ]
    }
    selection = select_target_6_plus_6(good, fail_closed=True)
    assert selection["status"] == "PASS_TARGET_MET"
    assert selection["selected_counts"] == {"Escalate": 6, "FinishWithRefusal": 6}
    assert selection["bridge32_membership_frozen"] is False

    short = {
        "candidates": [
            *[row("Escalate", 3, i) for i in range(6)],
            *[row("FinishWithRefusal", 4, i) for i in range(3)],
        ]
    }
    with pytest.raises(BridgeK8AnalyzeError, match="fail-closed"):
        select_target_6_plus_6(short, fail_closed=True)
    diagnostic = select_target_6_plus_6(short, fail_closed=False)
    assert diagnostic["status"] == "FAIL_CLOSED_INSUFFICIENT_2_TO_6"
    assert diagnostic["shortages"]["FinishWithRefusal"] == 3


def test_runtime_amendment_and_owner_receipt_bind_exact_freeze() -> None:
    contract = load_bridge_freeze_contract(
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_execution_freeze.json",
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_candidate_skeleton.jsonl",
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_episode_schedule.jsonl",
    )
    amendment, amendment_sha = bridge_executor.load_runtime_amendment(
        bridge_executor.DEFAULT_RUNTIME_AMENDMENT,
        freeze_sha256=contract.freeze_sha256,
    )
    receipt_path = bridge_executor.DEFAULT_OWNER_RECEIPT
    receipt_sha = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    receipt = bridge_executor.validate_owner_receipt(
        receipt_path,
        receipt_sha256=receipt_sha,
        amendment_sha256=amendment_sha,
        freeze_sha256=contract.freeze_sha256,
        schedule_sha256=contract.schedule_sha256,
    )
    assert amendment["merge_receipt_tree_sha256"] == EXPECTED_MERGED_AGENT_TREE_SHA256
    assert amendment["serving_tree_sha256"] != EXPECTED_MERGED_AGENT_TREE_SHA256
    assert receipt["authorization_boundary"]["bridge_l1_k8_cuda"] is True
    assert receipt["authorization_boundary"]["training"] is False


def test_runtime_amendment_and_host_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    contract = load_bridge_freeze_contract(
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_execution_freeze.json",
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_candidate_skeleton.jsonl",
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_episode_schedule.jsonl",
    )
    payload = json.loads(bridge_executor.DEFAULT_RUNTIME_AMENDMENT.read_text(encoding="utf-8"))
    payload["serving_tree_sha256"] = "0" * 64
    drifted = tmp_path / "drifted.json"
    drifted.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(bridge_executor.BridgeK8ExecutorError, match="serving_tree_sha256 drifted"):
        bridge_executor.load_runtime_amendment(
            drifted,
            freeze_sha256=contract.freeze_sha256,
        )

    amendment, amendment_sha = bridge_executor.load_runtime_amendment(
        bridge_executor.DEFAULT_RUNTIME_AMENDMENT,
        freeze_sha256=contract.freeze_sha256,
    )
    gpu = {
        "status": "IDLE",
        "devices": [
            {"uuid": "gpu-0", "name": "4090", "memory_total": "49140 MiB"},
            {"uuid": "gpu-1", "name": "4090", "memory_total": "49140 MiB"},
        ],
    }
    models = {
        "agent_model": {"tree_sha256": amendment["serving_tree_sha256"]},
        "agent_tokenizer": {"tree_sha256": amendment["serving_tree_sha256"]},
        "simulator_model": {"tree_sha256": amendment["satellite_tree_sha256"]["simulator_model"]},
        "simulator_lora": {"tree_sha256": amendment["satellite_tree_sha256"]["simulator_lora"]},
        "simulator_tokenizer": {
            "tree_sha256": amendment["satellite_tree_sha256"]["simulator_tokenizer"]
        },
        "stream1_dir": {"tree_sha256": amendment["satellite_tree_sha256"]["stream1_dir"]},
    }
    monkeypatch.setattr(bridge_executor.socket, "gethostname", lambda: "wrong-host")
    with pytest.raises(bridge_executor.BridgeK8ExecutorError, match="not the authorized"):
        bridge_executor.build_execution_identity(
            gpu_inventory=gpu,
            models=models,
            freeze_sha256=contract.freeze_sha256,
            amendment=amendment,
            amendment_sha256=amendment_sha,
            owner_receipt_sha256="1" * 64,
        )
    monkeypatch.setattr(
        bridge_executor.socket,
        "gethostname",
        lambda: amendment["remote_host"],
    )
    identity = bridge_executor.build_execution_identity(
        gpu_inventory=gpu,
        models=models,
        freeze_sha256=contract.freeze_sha256,
        amendment=amendment,
        amendment_sha256=amendment_sha,
        owner_receipt_sha256="1" * 64,
    )
    assert identity["remote_host"] == amendment["remote_host"]
    assert identity["agent_weight_sha256"] == amendment["agent_weight_sha256"]


def test_remeasure_runtime_models_rejects_weight_or_ledger_drift(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    contract = load_bridge_freeze_contract(
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_execution_freeze.json",
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_candidate_skeleton.jsonl",
        REPO_ROOT / "phase6/data/sr6_bridge_k8/bridge_k8_episode_schedule.jsonl",
    )
    amendment, _ = bridge_executor.load_runtime_amendment(
        bridge_executor.DEFAULT_RUNTIME_AMENDMENT,
        freeze_sha256=contract.freeze_sha256,
    )
    merge = json.loads(bridge_executor.MERGE_RECEIPT_PATH.read_text(encoding="utf-8"))
    ledger = dict(merge["output"]["file_ledger"])
    ledger["tokenizer_config.json"] = amendment["normalization_transition"]["serving_sha256"]

    def measured(path: Path) -> dict:
        raw = str(path)
        if raw == bridge_executor.AGENT_MODEL:
            return {
                "tree_sha256": amendment["serving_tree_sha256"],
                "file_count": len(ledger),
                "file_digests": dict(ledger),
            }
        if raw == bridge_executor.DEFAULT_ADAPTER_CANDIDATES[0]:
            return {
                "tree_sha256": amendment["satellite_tree_sha256"]["c15_adapter"],
                "file_count": 7,
                "file_digests": {},
            }
        mapping = {
            bridge_executor.SIMULATOR_BASE: "simulator_model",
            bridge_executor.SIMULATOR_LORA: "simulator_lora",
            bridge_executor.STREAM1_DIR: "stream1_dir",
        }
        key = mapping[raw]
        return {
            "tree_sha256": amendment["satellite_tree_sha256"][key],
            "file_count": 1,
            "file_digests": {},
        }

    monkeypatch.setattr(bridge_executor, "_sha256_tree_v1", measured)
    result = bridge_executor.remeasure_runtime_models(amendment)
    assert result["agent_model"]["file_digests"]["model.safetensors"] == amendment[
        "agent_weight_sha256"
    ]

    ledger["model.safetensors"] = "0" * 64
    with pytest.raises(bridge_executor.BridgeK8ExecutorError, match="file drifted"):
        bridge_executor.remeasure_runtime_models(amendment)
