"""CPU-only seams for the additive Plan 030 P4-T3/T6 FWRP2 runtime lane."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phase6 import plan030_p4_t6_fwrp2_executor as fwrp2

REPO = Path(__file__).resolve().parents[2]
EVIDENCE = REPO / "phase6/artifacts/plan030_p4_t5_diagnostic_k8_evidence"
RECEIPT = EVIDENCE / "diagnostic_k8_owner_receipt.json"
MANIFEST = EVIDENCE / "runtime_manifest.json"
REBOUND_MANIFEST = EVIDENCE / "runtime_manifest_rebound_simulator.json"
REBIND_RECEIPT = EVIDENCE / "diagnostic_k8_simulator_rebind_receipt.json"
LAUNCHER = REPO / "phase6/cuda-packets/PLAN030-P4-GPUC-FWRP2/launch_t5_diagnostic_k8_fwrp2.sh"


def test_default_contract_is_exact_t5_treatment_only_scope() -> None:
    contract = fwrp2.load_fwrp2_contract()
    assert len(contract.schedule) == 192
    assert len({row["task_id"] for row in contract.schedule}) == 24
    assert contract.binding_id == fwrp2.EXPECTED_BINDING_ID
    assert contract.config_sha256 == fwrp2.FROZEN_REWARD["config_sha256"]
    partitions = fwrp2.partition_fwrp2_workers(contract)
    assert {key: len(value) for key, value in partitions.items()} == {"0": 96, "1": 96}
    assert contract.diagnostic_scope == fwrp2.T5_DIAGNOSTIC_SCOPE


def test_fwrp2_checkpoint_path_and_tree_are_explicitly_bound() -> None:
    result = fwrp2.validate_checkpoint_binding(
        Path(fwrp2.FWRP2_CHECKPOINT_PATH),
        observed_tree_sha256=fwrp2.FWRP2_TREE_SHA256,
    )
    assert result["path"] == fwrp2.FWRP2_CHECKPOINT_PATH
    assert result["tree_sha256"] == fwrp2.FWRP2_TREE_SHA256
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="checkpoint path"):
        fwrp2.validate_checkpoint_binding(
            Path("/tmp/not-C15-FWRP2"), observed_tree_sha256=fwrp2.FWRP2_TREE_SHA256
        )
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="checkpoint tree"):
        fwrp2.validate_checkpoint_binding(
            Path(fwrp2.FWRP2_CHECKPOINT_PATH), observed_tree_sha256="0" * 64
        )


def test_schedule_rejects_probe48_and_absdel32_rows() -> None:
    contract = fwrp2.load_fwrp2_contract()
    for row in contract.schedule:
        text = json.dumps(row, sort_keys=True).lower()
        assert "probe48" not in text
        assert "absdel32" not in text
        assert row["panel_role"] == "BRIDGE_L1_DIFFICULTY_SCREEN"
        assert row["status"] == "K8_EPISODE_PENDING_NOT_EXECUTED"


def test_new_authority_does_not_use_legacy_executor_or_launcher() -> None:
    source = (REPO / "phase6/plan030_p4_t6_fwrp2_executor.py").read_text(encoding="utf-8")
    assert "sr6_bridge_k8_executor" not in source
    assert "sr6_c15_rek8_executor" not in source
    assert "launch_gpuc_fwrp2.sh" not in source


def test_static_gate_accepts_materialized_receipt_and_manifest() -> None:
    result = fwrp2.validate_static_bindings(
        receipt_path=RECEIPT,
        manifest_path=MANIFEST,
        receipt_sha256=fwrp2.T5_OWNER_RECEIPT_SHA256,
        manifest_sha256=fwrp2.T5_RUNTIME_MANIFEST_SHA256,
    )
    assert result["status"] == "FWRP2_STATIC_BINDINGS_PASS"
    assert result["budget_gate"]["external_provider_call_budget"] == 0
    assert result["budget_gate"]["max_cuda_sessions"] == 1
    assert result["budget_gate"]["wallclock_constraint"] == "OWNER_MONITORED_NO_TOTAL_CAP"


def test_simulator_rebind_gate_cross_binds_effective_identity(tmp_path: Path) -> None:
    result = fwrp2.validate_static_bindings(
        receipt_path=RECEIPT,
        manifest_path=REBOUND_MANIFEST,
        receipt_sha256=fwrp2.T5_OWNER_RECEIPT_SHA256,
        manifest_sha256=fwrp2._sha_file(REBOUND_MANIFEST),
        simulator_rebind_receipt_path=REBIND_RECEIPT,
        simulator_rebind_receipt_sha256=fwrp2._sha_file(REBIND_RECEIPT),
    )
    assert result["simulator_binding_mode"] == "OWNER_AUTHORIZED_RUNTIME_REBIND_BASE_ONLY"
    assert (
        result["simulator"]["model_tree_sha256"]
        == "ea24c4bbfd4aa465e33f77512691b9673b123b317247ef02425dffcaf2a986c7"
    )

    tampered = json.loads(REBIND_RECEIPT.read_bytes())
    tampered["paths"] = dict(tampered["paths"])
    tampered["paths"]["base"] = "/tmp/not-the-bound-simulator"
    tampered_path = tmp_path / "tampered_rebind.json"
    tampered_path.write_bytes(fwrp2.canonical(tampered))
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="asset path drift"):
        fwrp2.validate_simulator_rebind_receipt(
            receipt_path=tampered_path,
            receipt_sha256=fwrp2._sha_file(tampered_path),
            manifest_path=REBOUND_MANIFEST,
            manifest_sha256=fwrp2._sha_file(REBOUND_MANIFEST),
            original_owner_receipt_sha256=fwrp2.T5_OWNER_RECEIPT_SHA256,
        )


def test_gpu_lease_rejects_stale_parent(tmp_path: Path) -> None:
    lease = {
        "status": "PARENT_GPU_LEASE_ACTIVE",
        "parent_pid": 1,
        "host": __import__("socket").gethostname(),
        "expires_at": 4_000_000_000.0,
        "manifest_sha256": "m",
        "owner_receipt_sha256": "r",
        "simulator_binding_mode": "FROZEN_PACKET_IDENTITY",
        "gpu_inventory": {"status": "IDLE", "devices": ["0", "1"]},
    }
    path = tmp_path / "gpu_lease.json"
    path.write_bytes(fwrp2.canonical(lease))
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="parent drift"):
        fwrp2.validate_gpu_lease(
            lease_path=path,
            identity={
                "runtime_manifest_sha256": "m",
                "owner_receipt_sha256": "r",
                "simulator_binding_mode": "FROZEN_PACKET_IDENTITY",
                "gpu_lease_path": str(path),
                "gpu_lease_token": None,
            },
            shard="0",
        )


def test_static_gate_fails_closed_on_receipt_or_manifest_drift(tmp_path: Path) -> None:
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="receipt SHA"):
        fwrp2.validate_static_bindings(
            receipt_path=RECEIPT,
            manifest_path=MANIFEST,
            receipt_sha256="0" * 64,
            manifest_sha256=fwrp2.T5_RUNTIME_MANIFEST_SHA256,
        )
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="manifest SHA"):
        fwrp2.validate_static_bindings(
            receipt_path=RECEIPT,
            manifest_path=MANIFEST,
            receipt_sha256=fwrp2.T5_OWNER_RECEIPT_SHA256,
            manifest_sha256="0" * 64,
        )

    manifest_copy = tmp_path / "runtime_manifest.json"
    payload = json.loads(MANIFEST.read_bytes())
    payload["agent_merged_tree_sha256"] = fwrp2.FWRP2_TREE_SHA256[:-1] + "0"
    manifest_copy.write_bytes(fwrp2.canonical(payload))
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="manifest SHA"):
        fwrp2.validate_static_bindings(
            receipt_path=RECEIPT,
            manifest_path=manifest_copy,
            receipt_sha256=fwrp2.T5_OWNER_RECEIPT_SHA256,
            manifest_sha256=fwrp2.T5_RUNTIME_MANIFEST_SHA256,
        )

    manifest_payload = json.loads(MANIFEST.read_bytes())
    manifest_payload["serving_form"] = "legacy_lora"
    manifest_copy.write_bytes(fwrp2.canonical(manifest_payload))
    receipt_payload = json.loads(RECEIPT.read_bytes())
    receipt_payload["binding"] = dict(receipt_payload["binding"])
    receipt_payload["binding"]["treatment_runtime_manifest_path"] = str(manifest_copy)
    receipt_payload["binding"]["treatment_runtime_manifest_sha256"] = fwrp2._sha_file(manifest_copy)
    receipt_copy = tmp_path / "owner_receipt.json"
    receipt_copy.write_bytes(fwrp2.canonical(receipt_payload))
    with pytest.raises(fwrp2.Fwrp2ExecutorError, match="serving form"):
        fwrp2.validate_static_bindings(
            receipt_path=receipt_copy,
            manifest_path=manifest_copy,
            receipt_sha256=fwrp2._sha_file(receipt_copy),
            manifest_sha256=fwrp2._sha_file(manifest_copy),
        )


def test_dry_run_returns_two_worker_commands_without_invocation(tmp_path: Path) -> None:
    result = fwrp2.build_dry_run(
        output_dir=tmp_path / "run",
        identity_path=tmp_path / "run" / "identity.json",
        receipt_path=RECEIPT,
        manifest_path=MANIFEST,
        receipt_sha256=fwrp2.T5_OWNER_RECEIPT_SHA256,
        manifest_sha256=fwrp2.T5_RUNTIME_MANIFEST_SHA256,
    )
    assert result["status"] == "FWRP2_DRY_RUN_READY_NO_EXECUTION"
    assert result["invoked"] is False
    assert len(result["commands"]) == 2
    assert {command[command.index("--shard") + 1] for command in result["commands"]} == {"0", "1"}
    assert all("--fwrp2-checkpoint" in command for command in result["commands"])


class _FakeProcess:
    def __init__(self, *, running: bool = True) -> None:
        self.running = running
        self.terminated = False
        self.killed = False
        self.waited = False

    def poll(self) -> int | None:
        return None if self.running else 0

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        del timeout
        self.waited = True
        return 0

    def kill(self) -> None:
        self.killed = True
        self.running = False


def test_launcher_is_thin_and_delegates_only_to_new_authority() -> None:
    source = LAUNCHER.read_text(encoding="utf-8")
    assert "phase6.plan030_p4_t6_fwrp2_executor" in source
    assert 'exec "$PYTHON_BIN"' in source
    assert "sr6_bridge_k8_executor" not in source
    assert "sr6_c15_rek8_executor" not in source
    assert "launch_gpuc_fwrp2.sh" not in source
    assert "nvidia-smi" not in source


def test_worker_teardown_terminates_and_kills_siblings() -> None:
    first = _FakeProcess()
    second = _FakeProcess()
    fwrp2.teardown_siblings([first, second])
    assert first.terminated is True
    assert second.terminated is True
    assert first.waited is True
    assert second.waited is True
    assert first.killed is True
    assert second.killed is True
