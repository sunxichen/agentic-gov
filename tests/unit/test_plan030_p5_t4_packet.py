"""CPU-only unit tests for P5-T4 contract / schedule / packet freeze."""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p5_t4_contract as contract
import phase6.plan030_p5_t4_packet as packet
import phase6.plan030_p5_t4_schedule as schedule
import pytest

REPO = Path(__file__).resolve().parents[2]


def test_contract_payload_pins_and_r2_rule() -> None:
    payload = contract.build_contract_payload()
    assert payload["contract_id"] == contract.CONTRACT_ID
    assert payload["scientific_pins"]["membership_tasks_sha256"] == (
        contract.MEMBERSHIP_TASKS_SHA256
    )
    assert payload["hard_stop_registry"]["r2"]["red_event"].startswith(
        "one_sided_99pct_upper_CI"
    )
    assert payload["hard_stop_registry"]["r2"]["sentinel_stopping_authority"] is False
    assert "finish_point_estimate_below_-1.64pp" in payload["hard_stop_registry"]["r2"][
        "forbidden_hard_stops"
    ]
    assert payload["hard_stop_registry"]["a_class_quality"]["alert_action"].startswith(
        "stratified_confirmation_probe"
    )
    assert payload["authorization_boundaries"]["execution_authorized"] is False
    assert payload["train_shape"]["base_rollouts"] == 32000


def test_contract_freeze_verify_roundtrip(tmp_path: Path) -> None:
    data = tmp_path / "contract"
    evidence = tmp_path / "evidence"
    frozen = contract.freeze_contract(data_dir=data, evidence_dir=evidence)
    assert (data / "contract.json").is_file()
    assert frozen["self_sha256"]
    assert len(frozen["expert_source_digests"]) == 3
    for dig in frozen["expert_source_digests"]:
        assert len(dig["sha256"]) == 64
        assert (REPO / dig["path"]).is_file()
    verified = contract.verify_contract(data_dir=data)
    assert verified["status"] == "PASS_VERIFY"
    assert verified["self_sha256"] == frozen["self_sha256"]


def test_contract_verify_detects_tamper(tmp_path: Path) -> None:
    data = tmp_path / "contract"
    evidence = tmp_path / "evidence"
    contract.freeze_contract(data_dir=data, evidence_dir=evidence)
    path = data / "contract.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    obj["train_shape"]["base_steps"] = 999
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(contract.P5T4ContractError, match="self_sha"):
        contract.verify_contract(data_dir=data)


def test_schedule_small_build_constraints() -> None:
    sched = schedule.build_schedule(steps=20, seed_root=20260609)
    rows = sched["groups"]
    assert len(rows) == 20 * 8
    by_step: dict[int, list] = {}
    for r in rows:
        by_step.setdefault(r["step"], []).append(r)
    for step, groups in by_step.items():
        assert len(groups) == 8
        terms = {g["expected_terminal_action"] for g in groups}
        tts = {g["task_type"] for g in groups}
        assert terms == {"Escalate", "Finish", "FinishWithRefusal"}
        assert len(tts) == 4
        assert len({g["task_id"] for g in groups}) == 8
        assert sum(1 for g in groups if g["role"] == "finish_anchor") == 2
        assert sum(1 for g in groups if g["role"] == "rare_action_core") == 4
        # rare core Esc/FWR balance
        rare = [g for g in groups if g["role"] == "rare_action_core"]
        esc = sum(1 for g in rare if g["expected_terminal_action"] == "Escalate")
        fwr = sum(
            1 for g in rare if g["expected_terminal_action"] == "FinishWithRefusal"
        )
        assert esc == 2 and fwr == 2, (step, esc, fwr)


def test_schedule_write_verify(tmp_path: Path) -> None:
    out = tmp_path / "sched"
    evidence = tmp_path / "ev"
    sched = schedule.build_schedule(steps=10, seed_root=7)
    meta = schedule.write_schedule(sched, out_dir=out, evidence_dir=evidence)
    assert meta["schedule_sha256"]
    v = schedule.verify_schedule(out_dir=out)
    assert v["status"] == "PASS_VERIFY"
    assert v["n_groups"] == 80


def test_packet_freeze_verify_uses_repo_artifacts() -> None:
    # Integration against the frozen in-repo packet if present; else freeze to tmp.
    # Prefer verify of committed freeze when available.
    packet_dir = REPO / "phase6/data/plan030_p5_t4_packet_v1"
    if (packet_dir / "request_packet.json").is_file():
        result = packet.verify_packet(packet_dir=packet_dir)
        assert result["status"] == "PASS_VERIFY"
        assert result["self_sha256"]
        req = json.loads((packet_dir / "request_packet.json").read_text(encoding="utf-8"))
        assert req["authorization_boundaries"]["execution_authorized"] is False
        assert req["authorization_boundaries"]["cuda"] is False
        assert req["train_shape"]["base_rollouts"] == 32000
    else:
        pytest.skip("in-repo packet not frozen yet")


def test_expert_sources_landed() -> None:
    for src in contract.EXPERT_SOURCES:
        path = REPO / src["path"]
        assert path.is_file(), src["path"]
        text = path.read_text(encoding="utf-8")
        assert len(text) > 1000
        assert "P5-T4" in text or "P5-T4" in text.replace("P5‑T4", "P5-T4")
