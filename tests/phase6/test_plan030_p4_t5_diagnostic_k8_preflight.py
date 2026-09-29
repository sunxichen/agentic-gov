"""CPU-only tests for the P4/T5 diagnostic K8 preflight seam."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from phase6 import plan030_p4_t5_diagnostic_k8_preflight as preflight

REPO = Path(__file__).resolve().parents[2]
PACKET = REPO / "phase6/artifacts/plan030_p4_t5_audit_evidence/diagnostic_k8_request_packet.json"
TEMPLATE = (
    REPO / "phase6/artifacts/plan030_p4_t5_audit_evidence/diagnostic_k8_owner_receipt.template.json"
)
AMENDMENT = REPO / "phase6/artifacts/plan030_p4_owner_amendment_v1_evidence/owner_amendment_v1.json"
SCHEDULE = REPO / "phase6/data/sr6_bridge_k8/bridge_k8_episode_schedule.jsonl"
T5_EVIDENCE = REPO / "phase6/artifacts/plan030_p4_t5_diagnostic_k8_evidence"
T5_MANIFEST = T5_EVIDENCE / "runtime_manifest.json"
T5_RECEIPT = T5_EVIDENCE / "diagnostic_k8_owner_receipt.json"
T5_HANDOFF = T5_EVIDENCE / "runtime_handoff.json"


def _tree_sha256(root: Path) -> str:
    records = []
    for path in sorted(path for path in root.rglob("*") if path.is_file()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        records.append(f"{path.relative_to(root).as_posix()}:{digest}")
    return hashlib.sha256("\n".join(records).encode()).hexdigest()


def _runtime_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "weights.bin").write_bytes(b"tiny checkpoint")
    source_root = tmp_path / "runtime-source"
    source_root.mkdir()
    source = source_root / "runner.py"
    source.write_bytes(b"exact runtime source")

    checkpoint_tree = _tree_sha256(checkpoint)
    source_tree = preflight.runtime_source_tree_sha256(source_root)
    frozen_simulator = {"model_tree_sha256": "1" * 64}
    frozen_reward = {"config_sha256": "2" * 64}
    frozen_evaluator = {"free_rollout_eval_code_sha256": "3" * 64}
    monkeypatch.setattr(preflight, "C15_FWRP2_TREE_SHA256", checkpoint_tree)
    monkeypatch.setattr(preflight, "FROZEN_SIMULATOR", frozen_simulator)
    monkeypatch.setattr(preflight, "FROZEN_REWARD", frozen_reward)
    monkeypatch.setattr(preflight, "FROZEN_EVALUATOR", frozen_evaluator)

    manifest = {
        "document_type": "PLAN030_P4_T5_DIAGNOSTIC_K8_RUNTIME_MANIFEST",
        "program": preflight.PROGRAM,
        "agent_label": "C15-FWRP2",
        "agent_merged_tree_sha256": checkpoint_tree,
        "checkpoint_tree_sha256": checkpoint_tree,
        "checkpoint_path": str(checkpoint),
        "no_held_out_tasks": True,
        "no_eval_gradient": True,
        "external_provider_call_budget": 0,
        "frozen_simulator": frozen_simulator,
        "frozen_reward": frozen_reward,
        "frozen_evaluator": frozen_evaluator,
        "runtime_source_root": str(source_root),
        "runtime_source_files": {"runner.py": hashlib.sha256(source.read_bytes()).hexdigest()},
        "runtime_source_tree_sha256": source_tree,
    }
    manifest_path = tmp_path / "runtime-manifest.json"
    manifest_path.write_bytes(preflight.canonical(manifest))
    return {
        "checkpoint": checkpoint,
        "checkpoint_tree": checkpoint_tree,
        "manifest": manifest_path,
        "manifest_payload": manifest,
        "source_root": source_root,
    }


def _runtime_report(fixture: dict[str, Any]) -> dict[str, Any]:
    manifest_path = fixture["manifest"]
    return preflight.inspect_runtime_inputs(
        packet_binding={"treatment_tree_sha256": preflight.C15_FWRP2_TREE_SHA256},
        checkpoint_path=fixture["checkpoint"],
        runtime_manifest_path=manifest_path,
        expected_runtime_manifest_sha256=preflight.file_sha256(manifest_path),
    )


def _rewrite_manifest(fixture: dict[str, Any]) -> None:
    manifest_path = fixture["manifest"]
    manifest_path.write_bytes(preflight.canonical(fixture["manifest_payload"]))


def test_frozen_packet_and_schedule_are_exactly_bound() -> None:
    binding = preflight.validate_frozen_packet(
        packet_path=PACKET,
        amendment_path=AMENDMENT,
        schedule_path=SCHEDULE,
    )

    assert binding["status"] == "PACKET_BINDING_PASS"
    assert binding["packet_self_sha256"] == preflight.PACKET_SELF_SHA256
    assert binding["amendment_self_sha256"] == preflight.AMENDMENT_SELF_SHA256
    assert binding["treatment_tree_sha256"] == preflight.C15_FWRP2_TREE_SHA256
    assert binding["control_tree_sha256"] == preflight.C15_CONTROL_TREE_SHA256
    assert binding["schedule_rows"] == 192
    assert binding["schedule_sha256"] == preflight.SCHEDULE_SHA256
    assert binding["candidate_count"] == 24
    assert binding["k"] == 8
    assert binding["no_held_out_tasks"] is True
    assert binding["no_eval_gradient"] is True


def test_default_cpu_preflight_is_deterministic_and_fail_closed() -> None:
    report = preflight.cpu_preflight(
        packet_path=PACKET,
        amendment_path=AMENDMENT,
        template_path=TEMPLATE,
        schedule_path=SCHEDULE,
    )

    assert report["status"] == "BLOCKED_FAIL_CLOSED"
    assert report["packet"]["status"] == "PACKET_BINDING_PASS"
    assert report["receipt"]["status"] == "OWNER_RECEIPT_MISSING"
    assert report["receipt"]["template_status"] == "UNSIGNED_TEMPLATE_PRESENT"
    assert report["runtime"]["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["runtime"]["code_identity_authority"] == (
        preflight.CODE_IDENTITY_AUTHORITY_UNAVAILABLE
    )
    assert report["model_load_authorized"] is False
    assert report["provider_calls_authorized"] is False
    assert report["diagnostic_scope"] == preflight.T5_DIAGNOSTIC_SCOPE
    assert {
        "OWNER_RECEIPT_NOT_MATERIALIZED",
        "FWRP2_RUNTIME_MANIFEST_UNAVAILABLE",
        "FWRP2_CHECKPOINT_TREE_UNAVAILABLE",
    }.issubset(set(report["blocker_codes"]))
    assert report["cuda_authorized"] is False
    assert report["execution"]["started"] is False
    assert report["execution"]["actual"] is False
    assert report["legacy_executor_reuse"]["allowed"] is False
    assert report["legacy_executor_reuse"]["status"] == "FORBIDDEN_NOT_REUSED"


def test_template_cannot_be_used_as_owner_receipt() -> None:
    with pytest.raises(preflight.DiagnosticPreflightError, match="unsigned template"):
        preflight.validate_owner_receipt(
            receipt_path=TEMPLATE,
            receipt_sha256=preflight.file_sha256(TEMPLATE),
            packet_path=PACKET,
            amendment_path=AMENDMENT,
            template_path=TEMPLATE,
        )


def test_owner_receipt_is_packet_first_and_exactly_scoped(tmp_path: Path) -> None:
    template = json.loads(TEMPLATE.read_bytes())
    receipt: dict[str, Any] = dict(template)
    receipt.update(
        {
            "document_type": preflight.OWNER_RECEIPT_DOCUMENT_TYPE,
            "status": "OWNER_APPROVED_DIAGNOSTIC_K8_ONLY",
            "execution_authorized": True,
            "diagnostic_k8_authorized": True,
            "cuda_authorized": True,
            "owner_decision_id": "OWNER-T5-DIAGNOSTIC-K8",
            "decision_source": preflight.OWNER_DECISION_SOURCE,
            "decision_recorded_by": preflight.OWNER_DECISION_RECORDED_BY,
            "owner_signature": preflight.OWNER_SIGNATURE_NOT_PRESENT,
        }
    )
    receipt["diagnostic_scope"] = dict(preflight.T5_DIAGNOSTIC_SCOPE)
    receipt["authorization"] = {
        "diagnostic_k8": True,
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
    receipt["binding"] = dict(receipt["binding"])
    receipt["binding"].update(
        {
            "treatment_checkpoint_path": str(tmp_path / "C15-FWRP2"),
            "treatment_runtime_manifest_path": str(tmp_path / "runtime.json"),
            "treatment_checkpoint_tree_sha256": preflight.C15_FWRP2_TREE_SHA256,
            "treatment_runtime_manifest_sha256": "b" * 64,
        }
    )
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_bytes(preflight.canonical(receipt))

    validated = preflight.validate_owner_receipt(
        receipt_path=receipt_path,
        receipt_sha256=preflight.file_sha256(receipt_path),
        packet_path=PACKET,
        amendment_path=AMENDMENT,
        template_path=TEMPLATE,
    )
    assert validated["status"] == "OWNER_RECEIPT_VALID_DIAGNOSTIC_K8_ONLY"
    assert validated["diagnostic_k8_authorized"] is True
    assert validated["grpo_authorized"] is False
    assert validated["training_authorized"] is False
    assert validated["formal_eval_authorized"] is False
    assert validated["decision_source"] == preflight.OWNER_DECISION_SOURCE
    assert validated["decision_recorded_by"] == preflight.OWNER_DECISION_RECORDED_BY
    assert validated["owner_signature"] == preflight.OWNER_SIGNATURE_NOT_PRESENT
    assert validated["binding"]["max_cuda_sessions"] == 1
    assert "owner_signature_sha256" not in receipt
    assert "timestamp" not in receipt


def test_owner_handoff_rejects_decision_recorder_drift(tmp_path: Path) -> None:
    template = json.loads(TEMPLATE.read_bytes())
    receipt: dict[str, Any] = dict(template)
    receipt.update(
        {
            "document_type": preflight.OWNER_RECEIPT_DOCUMENT_TYPE,
            "status": "OWNER_APPROVED_DIAGNOSTIC_K8_ONLY",
            "execution_authorized": True,
            "diagnostic_k8_authorized": True,
            "cuda_authorized": True,
            "owner_decision_id": "OWNER-T5-DIAGNOSTIC-K8",
            "decision_source": preflight.OWNER_DECISION_SOURCE,
            "decision_recorded_by": "owner",
            "owner_signature": preflight.OWNER_SIGNATURE_NOT_PRESENT,
        }
    )
    receipt["diagnostic_scope"] = dict(preflight.T5_DIAGNOSTIC_SCOPE)
    receipt["authorization"] = {
        "diagnostic_k8": True,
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
    receipt["binding"] = dict(receipt["binding"])
    receipt["binding"].update(
        {
            "treatment_checkpoint_path": str(tmp_path / "C15-FWRP2"),
            "treatment_runtime_manifest_path": str(tmp_path / "runtime.json"),
            "treatment_checkpoint_tree_sha256": preflight.C15_FWRP2_TREE_SHA256,
            "treatment_runtime_manifest_sha256": "b" * 64,
        }
    )
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_bytes(preflight.canonical(receipt))

    with pytest.raises(preflight.DiagnosticPreflightError, match="owner decision recorder drift"):
        preflight.validate_owner_receipt(
            receipt_path=receipt_path,
            receipt_sha256=preflight.file_sha256(receipt_path),
            packet_path=PACKET,
            amendment_path=AMENDMENT,
            template_path=TEMPLATE,
        )


def test_truthy_model_load_authorization_fails_closed(tmp_path: Path) -> None:
    template = json.loads(TEMPLATE.read_bytes())
    receipt: dict[str, Any] = dict(template)
    receipt.update(
        {
            "document_type": preflight.OWNER_RECEIPT_DOCUMENT_TYPE,
            "status": "OWNER_APPROVED_DIAGNOSTIC_K8_ONLY",
            "execution_authorized": True,
            "diagnostic_k8_authorized": True,
            "cuda_authorized": True,
            "owner_decision_id": "OWNER-T5-DIAGNOSTIC-K8",
            "decision_source": preflight.OWNER_DECISION_SOURCE,
            "decision_recorded_by": preflight.OWNER_DECISION_RECORDED_BY,
            "owner_signature": preflight.OWNER_SIGNATURE_NOT_PRESENT,
            "model_load_authorized": True,
        }
    )
    receipt["diagnostic_scope"] = dict(preflight.T5_DIAGNOSTIC_SCOPE)
    receipt["authorization"] = {
        "diagnostic_k8": True,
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
    receipt["binding"] = dict(receipt["binding"])
    receipt["binding"].update(
        {
            "treatment_checkpoint_path": str(tmp_path / "checkpoint"),
            "treatment_runtime_manifest_path": str(tmp_path / "runtime.json"),
            "treatment_checkpoint_tree_sha256": preflight.C15_FWRP2_TREE_SHA256,
            "treatment_runtime_manifest_sha256": "b" * 64,
        }
    )
    receipt_path = tmp_path / "owner_receipt.json"
    receipt_path.write_bytes(preflight.canonical(receipt))

    with pytest.raises(preflight.DiagnosticPreflightError, match="forbidden authorization drift"):
        preflight.validate_owner_receipt(
            receipt_path=receipt_path,
            receipt_sha256=preflight.file_sha256(receipt_path),
            packet_path=PACKET,
            amendment_path=AMENDMENT,
            template_path=TEMPLATE,
        )


def test_valid_runtime_manifest_and_checkpoint_report_manifest_authority(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _runtime_fixture(tmp_path, monkeypatch)

    report = _runtime_report(fixture)

    assert report["status"] == "FWRP2_RUNTIME_BINDING_PASS"
    assert report["code_identity_authority"] == preflight.CODE_IDENTITY_AUTHORITY_MANIFEST
    assert report["runtime_manifest"]["code_identity_authority"] == (
        preflight.CODE_IDENTITY_AUTHORITY_MANIFEST
    )
    assert report["checkpoint"]["status"] == "CHECKPOINT_TREE_PASS"
    assert report["runtime_manifest"]["status"] == "FWRP2_RUNTIME_BINDING_PASS"
    assert report["blocker_codes"] == []


def test_actual_checkpoint_content_drift_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _runtime_fixture(tmp_path, monkeypatch)
    assert fixture["manifest_payload"]["checkpoint_tree_sha256"] == fixture["checkpoint_tree"]
    (fixture["checkpoint"] / "weights.bin").write_bytes(b"mutated checkpoint contents")

    report = _runtime_report(fixture)

    assert report["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["code_identity_authority"] == preflight.CODE_IDENTITY_AUTHORITY_UNAVAILABLE
    assert report["runtime_manifest"]["status"] == "RUNTIME_MANIFEST_BLOCKED"
    assert report["checkpoint"]["status"] == "CHECKPOINT_TREE_BLOCKED"
    assert report["checkpoint"]["reason"] == "exact C15-FWRP2 checkpoint tree unavailable"
    assert report["blocker_codes"] == [
        "FWRP2_RUNTIME_MANIFEST_UNAVAILABLE",
        "FWRP2_CHECKPOINT_TREE_UNAVAILABLE",
    ]


def test_runtime_manifest_expected_sha_drift_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _runtime_fixture(tmp_path, monkeypatch)
    report = preflight.inspect_runtime_inputs(
        packet_binding={"treatment_tree_sha256": preflight.C15_FWRP2_TREE_SHA256},
        checkpoint_path=fixture["checkpoint"],
        runtime_manifest_path=fixture["manifest"],
        expected_runtime_manifest_sha256="0" * 64,
    )

    assert report["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["code_identity_authority"] == preflight.CODE_IDENTITY_AUTHORITY_UNAVAILABLE
    assert report["runtime_manifest"]["reason"] == "runtime manifest SHA mismatch"


def test_runtime_manifest_checkpoint_path_drift_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _runtime_fixture(tmp_path, monkeypatch)
    fixture["manifest_payload"]["checkpoint_path"] = str(tmp_path / "other-checkpoint")
    _rewrite_manifest(fixture)

    report = _runtime_report(fixture)

    assert report["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["runtime_manifest"]["reason"] == "runtime manifest checkpoint path drift"
    assert report["checkpoint"]["status"] == "CHECKPOINT_TREE_PASS"


def test_runtime_manifest_checkpoint_tree_drift_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _runtime_fixture(tmp_path, monkeypatch)
    fixture["manifest_payload"]["checkpoint_tree_sha256"] = "f" * 64
    _rewrite_manifest(fixture)

    report = _runtime_report(fixture)

    assert report["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["runtime_manifest"]["reason"] == "runtime manifest checkpoint tree drift"
    assert report["checkpoint"]["status"] == "CHECKPOINT_TREE_PASS"


def test_runtime_manifest_source_file_hash_drift_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _runtime_fixture(tmp_path, monkeypatch)
    (fixture["source_root"] / "runner.py").write_bytes(b"mutated runtime source")

    report = _runtime_report(fixture)

    assert report["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["runtime_manifest"]["reason"].startswith("runtime source digest drift")
    assert report["checkpoint"]["status"] == "CHECKPOINT_TREE_PASS"


def test_runtime_manifest_source_tree_hash_drift_fails_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fixture = _runtime_fixture(tmp_path, monkeypatch)
    (fixture["source_root"] / "extra.py").write_bytes(b"unbound source")

    report = _runtime_report(fixture)

    assert report["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["runtime_manifest"]["reason"] == "runtime source tree drift"
    assert report["checkpoint"]["status"] == "CHECKPOINT_TREE_PASS"


def test_runtime_manifest_and_checkpoint_are_required_without_invented_defaults() -> None:
    report = preflight.inspect_runtime_inputs(
        packet_binding={
            "treatment_tree_sha256": preflight.C15_FWRP2_TREE_SHA256,
            "frozen_simulator": {},
            "frozen_reward": {},
            "frozen_evaluator": {},
        },
        checkpoint_path=None,
        runtime_manifest_path=None,
    )
    assert report["status"] == "FWRP2_RUNTIME_UNAVAILABLE"
    assert report["checkpoint_path"] is None
    assert report["runtime_manifest_path"] is None
    assert report["code_identity_authority"] == preflight.CODE_IDENTITY_AUTHORITY_UNAVAILABLE
    assert report["blocker_codes"] == [
        "FWRP2_RUNTIME_MANIFEST_UNAVAILABLE",
        "FWRP2_CHECKPOINT_TREE_UNAVAILABLE",
    ]


def test_materialized_t5_evidence_binds_variance_scope_and_static_handoff() -> None:
    summary = json.loads((T5_EVIDENCE / "evidence_hashes.json").read_bytes())
    manifest = preflight.validate_remote_runtime_manifest(
        manifest_path=T5_MANIFEST,
        expected_manifest_sha256=summary["manifest_sha256"],
    )
    receipt = preflight.validate_owner_receipt(
        receipt_path=T5_RECEIPT,
        receipt_sha256=summary["owner_receipt_sha256"],
        packet_path=PACKET,
        amendment_path=AMENDMENT,
        template_path=TEMPLATE,
    )
    handoff = json.loads(T5_HANDOFF.read_bytes())

    assert manifest["status"] == "REMOTE_RUNTIME_MANIFEST_PASS"
    assert manifest["diagnostic_scope"] == preflight.T5_DIAGNOSTIC_SCOPE
    assert receipt["diagnostic_scope"] == preflight.T5_DIAGNOSTIC_SCOPE
    assert receipt["binding"]["treatment_checkpoint_path"] == preflight.REMOTE_TREATMENT_PATH
    assert receipt["binding"]["treatment_checkpoint_tree_sha256"] == preflight.C15_FWRP2_TREE_SHA256
    assert handoff["status"] == "READY_FOR_INDEPENDENT_REVIEW_STATIC_RUNTIME_SYNCED"
    assert handoff["diagnostic_scope"] == preflight.T5_DIAGNOSTIC_SCOPE
    assert handoff["runtime_lane_dependency"]["status"] == "RUNTIME_AUTHORITY_SYNCED_NOT_INVOKED"
    assert handoff["runtime_lane_dependency"]["invoked"] is False


def test_remote_manifest_rejects_eval_only_scope_drift(tmp_path: Path) -> None:
    payload = json.loads(T5_MANIFEST.read_bytes())
    payload["diagnostic_scope"]["probe48_eval_only_forbidden"] = False
    drifted = tmp_path / "runtime_manifest.json"
    drifted.write_bytes(preflight.canonical(payload))

    with pytest.raises(preflight.DiagnosticPreflightError, match="diagnostic purpose/scope drift"):
        preflight.validate_remote_runtime_manifest(
            manifest_path=drifted,
            expected_manifest_sha256=preflight.file_sha256(drifted),
        )


def test_cpu_launcher_seam_never_constructs_legacy_or_cuda_command() -> None:
    source = (REPO / "phase6/plan030_p4_t5_diagnostic_k8_preflight.py").read_text()
    assert "sr6_bridge_k8_executor" not in source
    assert "nvidia-smi" not in source
    assert "import torch" not in source
    assert "subprocess" not in source

    spec = preflight.build_launcher_spec(
        report={"status": "BLOCKED_FAIL_CLOSED", "blocker_codes": ["missing"]}
    )
    assert spec["status"] == "LAUNCHER_BLOCKED"
    assert spec["command"] is None
    assert spec["execution_started"] is False
    assert spec["cuda_authorized"] is False


def test_packet_tamper_fails_closed(tmp_path: Path) -> None:
    packet = tmp_path / "packet.json"
    payload = json.loads(PACKET.read_bytes())
    payload["bindings"]["k"] = 7
    packet.write_bytes(preflight.canonical(payload))

    with pytest.raises(preflight.DiagnosticPreflightError, match="packet self-hash"):
        preflight.validate_frozen_packet(
            packet_path=packet,
            amendment_path=AMENDMENT,
            schedule_path=SCHEDULE,
        )
