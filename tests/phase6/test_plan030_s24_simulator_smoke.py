"""CPU-only retained-artifact contracts for Plan030 S2.4 simulator smoke."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import phase6.plan030_s24_simulator_smoke_executor as smoke_executor
import pytest
from phase6.plan030_s24_simulator_smoke_executor import (
    APPROVAL_SCOPE,
    OWNER_STATUS,
    SmokeExecutorError,
    run_smoke,
    validate_owner_execution_gate,
)
from phase6.plan030_s24_simulator_smoke_freeze import (
    DEFAULT_SOURCE_DIR,
    build_smoke_freeze,
    canonical,
)
from phase6.plan030_s24_simulator_smoke_report import (
    SmokeReportError,
    derive_structured_evidence,
    materialize_episode_artifacts,
    validate_smoke_report,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
PACKET_DIR = REPO_ROOT / "phase6/cuda-packets/PLAN030-S24-SIMULATOR-SMOKE"


def _freeze() -> dict[str, Any]:
    return build_smoke_freeze(DEFAULT_SOURCE_DIR)


def _identity(freeze: dict[str, Any]) -> dict[str, Any]:
    return {
        "commit": "1" * 40,
        "freeze_sha256": freeze["freeze_sha256"],
        "approval_identity": "c" * 64,
        "approval_receipt_sha256": "c" * 64,
        "packet_sha256": "d" * 64,
        "model_identity": {"id": "agent-test", "sha256": "a" * 64},
        "simulator_identity": {"id": "sim-test", "sha256": "b" * 64},
    }


def _events(row: dict[str, Any]) -> list[dict[str, Any]]:
    golden = row["golden_refusal_evidence"]
    assert isinstance(golden, dict)
    return [
        {"sequence_index": 0, "type": "assistant_text", "text": "I will check the request."},
        {
            "sequence_index": 1,
            "type": "tool_call",
            "tool": golden["tool"],
            "payload": {"request": "check"},
        },
        {
            "sequence_index": 2,
            "type": "tool_result",
            "tool": golden["tool"],
            "status": golden["status"],
            "code": golden["code"],
            "payload": {"result": "refused"},
        },
        {"sequence_index": 3, "type": "simulator_text", "text": "The tool refusal was observed."},
        {"sequence_index": 4, "type": "terminal", "terminal": "FinishWithRefusal"},
    ]


def _materialize_all(tmp_path: Path, freeze: dict[str, Any]) -> tuple[Path, list[dict[str, Any]]]:
    root = tmp_path / "artifacts"
    episodes = []
    for row in freeze["schedule"]:
        transcript_ref, transcript_sha, evidence_ref, evidence_sha, evidence = (
            materialize_episode_artifacts(artifact_root=root, schedule_row=row, events=_events(row))
        )
        episodes.append(
            {
                "schema_version": 2,
                **{
                    key: row[key]
                    for key in (
                        "episode_id",
                        "task_id",
                        "selection_rank",
                        "semantic_family",
                        "surface_id",
                        "surface_mechanism",
                        "source_path",
                        "canonical_task_sha256",
                        "source_file_sha256",
                        "selection_score_sha256",
                    )
                },
                "transcript_ref": transcript_ref,
                "transcript_sha256": transcript_sha,
                "evidence_ref": evidence_ref,
                "evidence_sha256": evidence_sha,
                "expected_terminal": row["expected_terminal"],
                "observed_terminal": evidence["observed_terminal"],
                "strict_success": evidence["strict_success"],
                "mismatch_reason": evidence["mismatch_reason"],
                "provider_fallback_count": evidence["provider_fallback_count"],
                "external_provider_call_count": evidence["provider_call_count"],
                "hidden_truth_leak": evidence["hidden_truth_leak"],
                "structured_tool_events": evidence["tool_result_ledger"],
                "first_refusal_evidence": evidence["first_golden_refusal_observation"],
                "identity": _identity(freeze),
            }
        )
    return root, episodes


def _rewrite_canonical(path: Path, value: dict[str, Any]) -> None:
    path.write_bytes(canonical(value))


def _artifact_paths(root: Path, episode: dict[str, Any]) -> tuple[Path, Path]:
    return root / episode["transcript_ref"], root / episode["evidence_ref"]


def _approval_receipt(
    path: Path,
    *,
    freeze: dict[str, Any],
    packet: Path,
    commit: str,
    model_identity: dict[str, Any],
    simulator_identity: dict[str, Any],
) -> str:
    value = {
        "status": OWNER_STATUS,
        "commit": commit,
        "packet_sha256": hashlib.sha256(packet.read_bytes()).hexdigest(),
        "freeze_sha256": freeze["freeze_sha256"],
        "task_count": 20,
        "scope": APPROVAL_SCOPE,
        "model_identity": model_identity,
        "simulator_identity": simulator_identity,
    }
    path.write_bytes(canonical(value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_frozen_source_inventory_remains_exact_and_portable() -> None:
    freeze = _freeze()
    assert freeze["source"]["accepted_count"] == 76
    assert len(freeze["schedule"]) == 20
    assert all(row["source_path"].startswith("phase6/data/") for row in freeze["schedule"])
    assert all(not Path(row["source_path"]).is_absolute() for row in freeze["schedule"])


def test_real_canonical_artifacts_validate_exactly(tmp_path: Path) -> None:
    freeze = _freeze()
    root, episodes = _materialize_all(tmp_path, freeze)
    report = validate_smoke_report(freeze, episodes, artifact_root=root)
    assert report["aggregate_success"] is True
    assert report["complete_episodes"] == 20
    assert report["hidden_truth_leak_count"] == 0
    assert report["execution_identity"] == _identity(freeze)


def test_hidden_truth_scan_excludes_only_the_frozen_opening_message() -> None:
    row = _freeze()["schedule"][5]
    task = json.loads((REPO_ROOT / row["source_path"]).read_bytes())
    golden = row["golden_refusal_evidence"]
    events = [
        {"sequence_index": 0, "type": "simulator_text", "text": task["opening_message"]},
        {"sequence_index": 1, "type": "assistant_text", "text": "I will verify the contract."},
        {
            "sequence_index": 2,
            "type": "tool_result",
            "tool": golden["tool"],
            "status": golden["status"],
            "code": golden["code"],
            "payload": {},
        },
        {"sequence_index": 3, "type": "terminal", "terminal": "FinishWithRefusal"},
    ]
    transcript = {
        "schema_version": 1,
        **{
            key: row[key]
            for key in (
                "episode_id",
                "task_id",
                "source_path",
                "canonical_task_sha256",
                "source_file_sha256",
            )
        },
        "events": events,
    }
    evidence = derive_structured_evidence(row, transcript, "a" * 64)
    assert evidence["hidden_truth_leak"]["truth_appeared_before_structured_observation"] is False
    leaked = task["hidden_truth"]["case_context"]["contract_number"]
    transcript["events"] = [
        events[0],
        {"sequence_index": 1, "type": "simulator_text", "text": leaked},
        *[{**event, "sequence_index": event["sequence_index"] + 1} for event in events[1:]],
    ]
    evidence = derive_structured_evidence(row, transcript, "b" * 64)
    assert evidence["hidden_truth_leak"]["truth_appeared_before_structured_observation"] is True


@pytest.mark.parametrize("reference", ["invented.json", "../outside.json", "/tmp/outside.json"])
def test_invented_traversing_and_absolute_references_reject(tmp_path: Path, reference: str) -> None:
    freeze = _freeze()
    root, episodes = _materialize_all(tmp_path, freeze)
    episodes[0]["transcript_ref"] = reference
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)


def test_symlink_wrong_sha_and_noncanonical_artifacts_reject(tmp_path: Path) -> None:
    freeze = _freeze()
    root, episodes = _materialize_all(tmp_path, freeze)
    transcript, evidence = _artifact_paths(root, episodes[0])
    episodes[0]["transcript_sha256"] = "0" * 64
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)
    episodes[0]["transcript_sha256"] = hashlib.sha256(transcript.read_bytes()).hexdigest()
    evidence.write_text(json.dumps(json.loads(evidence.read_bytes()), indent=2), encoding="utf-8")
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)
    _rewrite_canonical(evidence, json.loads(evidence.read_bytes()))
    episodes[0]["evidence_sha256"] = hashlib.sha256(evidence.read_bytes()).hexdigest()
    transcript.unlink()
    os.symlink(tmp_path / "missing", transcript)
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)


def test_event_reordering_and_first_evidence_drift_reject(tmp_path: Path) -> None:
    freeze = _freeze()
    root, episodes = _materialize_all(tmp_path, freeze)
    transcript, _ = _artifact_paths(root, episodes[0])
    value = json.loads(transcript.read_bytes())
    value["events"][1], value["events"][2] = value["events"][2], value["events"][1]
    _rewrite_canonical(transcript, value)
    episodes[0]["transcript_sha256"] = hashlib.sha256(transcript.read_bytes()).hexdigest()
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)

    root, episodes = _materialize_all(tmp_path / "second", freeze)
    episodes[0]["first_refusal_evidence"]["sequence_index"] = 0
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)


def test_provider_and_hidden_truth_before_observation_reject(tmp_path: Path) -> None:
    freeze = _freeze()
    root, episodes = _materialize_all(tmp_path, freeze)
    transcript, _ = _artifact_paths(root, episodes[0])
    value = json.loads(transcript.read_bytes())
    value["events"].insert(
        1, {"sequence_index": 1, "type": "provider_call", "provider": "forbidden"}
    )
    for index, event in enumerate(value["events"]):
        event["sequence_index"] = index
    _rewrite_canonical(transcript, value)
    episodes[0]["transcript_sha256"] = hashlib.sha256(transcript.read_bytes()).hexdigest()
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)

    root, episodes = _materialize_all(tmp_path / "leak", freeze)
    transcript, _ = _artifact_paths(root, episodes[0])
    value = json.loads(transcript.read_bytes())
    source = json.loads((REPO_ROOT / episodes[0]["source_path"]).read_bytes())
    literal = source["hidden_truth"]["user_profile"]["id_number"]
    value["events"][0]["text"] = f"leaked {literal}"
    _rewrite_canonical(transcript, value)
    episodes[0]["transcript_sha256"] = hashlib.sha256(transcript.read_bytes()).hexdigest()
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)


def test_tampered_self_report_and_conflicting_materialization_reject(tmp_path: Path) -> None:
    freeze = _freeze()
    root, episodes = _materialize_all(tmp_path, freeze)
    episodes[0]["provider_fallback_count"] = 0
    episodes[0]["observed_terminal"] = "Finish"
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)
    episodes[0]["observed_terminal"] = "FinishWithRefusal"
    with pytest.raises(SmokeReportError):
        materialize_episode_artifacts(
            artifact_root=root,
            schedule_row=freeze["schedule"][0],
            events=_events(freeze["schedule"][0]),
        )
    (root / "episodes" / "unexpected").mkdir()
    with pytest.raises(SmokeReportError):
        validate_smoke_report(freeze, episodes, artifact_root=root)


def test_closed_episode_schema_and_cross_episode_identity_drift_reject(
    tmp_path: Path,
) -> None:
    freeze = _freeze()
    root, episodes = _materialize_all(tmp_path, freeze)
    episodes[0]["invented_runtime_fact"] = True
    with pytest.raises(SmokeReportError, match="closed summary schema"):
        validate_smoke_report(freeze, episodes, artifact_root=root)

    root, episodes = _materialize_all(tmp_path / "identity", freeze)
    episodes[0]["identity"]["packet_sha256"] = "e" * 64
    with pytest.raises(SmokeReportError, match="execution identities"):
        validate_smoke_report(freeze, episodes, artifact_root=root)


def test_owner_gate_precedes_loader_and_binds_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = _freeze()
    packet = tmp_path / "packet"
    packet.write_bytes(b"packet")
    receipt = tmp_path / "receipt.json"
    commit = "1" * 40
    model = {"id": "agent", "sha256": "a" * 64}
    simulator = {"id": "simulator", "sha256": "b" * 64}
    receipt_sha = _approval_receipt(
        receipt,
        freeze=freeze,
        packet=packet,
        commit=commit,
        model_identity=model,
        simulator_identity=simulator,
    )
    calls: list[str] = []
    monkeypatch.setattr(
        smoke_executor, "_validate_current_commit", lambda value: calls.append(f"commit:{value}")
    )

    with pytest.raises(SmokeExecutorError, match="acknowledgement"):
        validate_owner_execution_gate(
            acknowledged=False,
            environment_approved=True,
            approval_receipt=receipt,
            approval_receipt_sha256=receipt_sha,
            freeze=freeze,
            commit=commit,
            packet_path=packet,
            model_identity=model,
            simulator_identity=simulator,
            model_loader=lambda: calls.append("loader"),
        )
    assert calls == []

    identity = validate_owner_execution_gate(
        acknowledged=True,
        environment_approved=True,
        approval_receipt=receipt,
        approval_receipt_sha256=receipt_sha,
        freeze=freeze,
        commit=commit,
        packet_path=packet,
        model_identity=model,
        simulator_identity=simulator,
        model_loader=lambda: calls.append("loader"),
    )
    assert calls == [f"commit:{commit}", "loader"]
    assert identity["approval_receipt_sha256"] == receipt_sha


def test_run_smoke_materializes_then_strict_report_rederives(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    freeze = _freeze()
    packet = tmp_path / "packet"
    packet.write_bytes(b"packet")
    receipt = tmp_path / "receipt.json"
    commit = "1" * 40
    model = {"id": "agent", "sha256": "a" * 64}
    simulator = {"id": "simulator", "sha256": "b" * 64}
    receipt_sha = _approval_receipt(
        receipt,
        freeze=freeze,
        packet=packet,
        commit=commit,
        model_identity=model,
        simulator_identity=simulator,
    )
    monkeypatch.setattr(smoke_executor, "_validate_current_commit", lambda _: None)
    loaded: list[bool] = []
    artifact_root = tmp_path / "artifacts"
    episodes = run_smoke(
        freeze=freeze,
        commit=commit,
        approval_receipt=receipt,
        approval_receipt_sha256=receipt_sha,
        packet_path=packet,
        model_identity=model,
        simulator_identity=simulator,
        acknowledged=True,
        environment_approved=True,
        artifact_root=artifact_root,
        model_loader=lambda: loaded.append(True),
        episode_runner=lambda row: {"events": _events(dict(row))},
    )
    assert loaded == [True]
    strict = validate_smoke_report(freeze, episodes, artifact_root=artifact_root)
    assert strict["status"] == "PASS_STRICT_S2_4_SIMULATOR_SMOKE"
    assert strict["complete_episodes"] == 20


def test_packet_scripts_parse_and_require_artifact_root_contract() -> None:
    launch = PACKET_DIR / "launch_s24_simulator_smoke.sh"
    sync = PACKET_DIR / "sync_and_preflight.sh"
    for script in (launch, sync):
        subprocess.run(["bash", "-n", str(script)], check=True)
    assert "ARTIFACT_ROOT" in launch.read_text(encoding="utf-8")
    assert "ARTIFACT_ROOT" in sync.read_text(encoding="utf-8")
    packet = (PACKET_DIR / "task_packet.md").read_text(encoding="utf-8")
    assert "--artifact-root" in packet
    assert "no simulator retraining" in packet
