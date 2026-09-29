"""CPU-only checks for the final K8 identity/wallclock owner packet."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from phase6.sr5_final_reward_v3_k8_runtime import runtime_code_sha256

from phase6 import sr5_final_reward_v3_k8_identity_preflight as preflight


def test_packet_is_blocked_exact_and_orchestrator_scoped() -> None:
    packet = preflight.build_blocked_owner_packet()
    assert packet["status"] == "BLOCKED_PENDING_OWNER_SIGNATURE_AND_EXECUTION_TIME_IDENTITY_PREFLIGHT"
    assert packet["exact_freeze"]["sha256"] == preflight.EXPECTED_FREEZE_SHA256
    assert packet["exact_freeze"]["episode_ceiling"] == 3120
    assert packet["exact_freeze"]["turn_ceiling"] == 15
    assert packet["execution_time_identity_receipt"]["status"].startswith("UNSET_BLOCKED")
    assert (
        packet["execution_time_identity_receipt"]["hard_wallclock_cap_seconds"]
        == preflight.OWNER_MONITORED_NO_TOTAL_CAP
    )
    assert packet["required_execution_contract"]["hard_wallclock_cap_seconds"] == (
        preflight.OWNER_MONITORED_NO_TOTAL_CAP
    )
    assert packet["required_execution_contract"]["total_wallclock_timer"] is False
    assert (
        packet["execution_time_identity_receipt"]["code_hashes"]["runner_adapter_sha256"]
        == runtime_code_sha256()
    )
    assert packet["orchestrator_agent_requirement"] == {
        "required": True,
        "orchestrator_only_not_rollout_model": True,
        "herdr_tab": "REQUIRED",
        "cli": "Grok CLI",
        "model": "grok-4.5",
        "reasoning": "medium",
    }
    assert packet["required_execution_contract"]["external_provider_calls"] == 0
    assert packet["required_execution_contract"]["final_holdout"] is False


def test_historical_wallclock_scaling_and_hard_cap_options() -> None:
    estimate = preflight.conservative_wallclock_estimate()
    assert estimate["historical"]["episodes"] == 960
    assert estimate["historical"]["dual_gpu_lease_seconds"] == 2766
    assert estimate["historical"]["avg_turns"] == pytest.approx(
        (13.464583333333334 + 13.658333333333333) / 2
    )
    assert estimate["conservative_15_turn_estimate_seconds"] > 9900
    assert estimate["recommendation"] == 14400
    assert [option["seconds"] for option in estimate["hard_cap_options"]] == [10800, 14400, 18000]


def test_packet_writer_is_canonical_and_cpu_only(tmp_path: Path) -> None:
    path = tmp_path / "owner_packet.json"
    digest = preflight.write_blocked_owner_packet(path)
    raw = path.read_bytes()
    value = json.loads(raw)
    canonical = (
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()
    assert raw == canonical
    assert len(digest) == 64
    assert "nvidia-smi" in value["execution_time_preflight_commands_NOT_EXECUTED"][2]


def test_local_cli_verifies_freeze_without_device_access(tmp_path: Path) -> None:
    path = tmp_path / "packet.json"
    assert preflight.main(["--verify-local-freeze-and-receipt-inputs-only", "--write-packet", str(path)]) == 0
    assert json.loads(path.read_text(encoding="utf-8"))["exact_freeze"]["candidate_ceiling"] == 390
