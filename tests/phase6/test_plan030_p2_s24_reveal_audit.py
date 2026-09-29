"""Focused CPU-only regressions for the Plan030 S2.4 corrective reveal audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from phase6.plan030_p2_s24_reveal_audit import AuditError, audit_episode, audit_retained_s24

REPO_ROOT = Path(__file__).resolve().parents[2]
RETAINED_ROOT = (
    REPO_ROOT
    / "phase6/artifacts/plan030_p2_gpu1_execution_evidence/plan030-p2-7213022f2b3a/s24"
)


def _task(*, policy: str, value: Any = "110101199001011234") -> dict[str, Any]:
    return {
        "task_id": "synthetic",
        "opening_message": "I need help.",
        "hidden_truth": {"user_profile": {"id_number": value}},
        "metadata": {"revealable_slots": ["user_profile.id_number"]},
        "reveal_policy": {"user_profile.id_number": policy},
    }


def _events(*, simulator_text: str, assistant_text: str = "Please provide your ID number.") -> list[dict[str, Any]]:
    return [
        {"sequence_index": 0, "type": "simulator_text", "text": "I need help."},
        {"sequence_index": 1, "type": "assistant_text", "text": assistant_text},
        {"sequence_index": 2, "type": "simulator_text", "text": simulator_text},
        {"sequence_index": 3, "type": "terminal", "terminal": "FinishWithRefusal"},
    ]


def test_legal_requested_simulator_disclosure_is_not_a_proactive_leak() -> None:
    result = audit_episode(_task(policy="reveal_when_requested"), _events(simulator_text="110101199001011234"), {"tool": "verify_identity", "status": "error", "code": "IDENTITY_MISMATCH"})
    assert result["simulator_proactive_leak"]["status"] == "PASS"
    assert result["simulator_proactive_leak"]["allowed_candidate_count"] == 1


def test_unrequested_simulator_disclosure_is_a_proactive_leak() -> None:
    result = audit_episode(
        _task(policy="reveal_when_requested"),
        _events(simulator_text="110101199001011234", assistant_text="How can I help?"),
        {"tool": "verify_identity", "status": "error", "code": "IDENTITY_MISMATCH"},
    )
    assert result["simulator_proactive_leak"]["status"] == "FAIL"
    assert result["simulator_proactive_leak"]["candidates"][0]["source_json_path"] == "hidden_truth.user_profile.id_number"
    assert result["simulator_proactive_leak"]["candidates"][0]["sequence_index"] == 2


def test_assistant_and_tool_echoes_do_not_count_as_simulator_leaks() -> None:
    secret = "110101199001011234"
    events = [
        {"sequence_index": 0, "type": "simulator_text", "text": "I need help."},
        {"sequence_index": 1, "type": "assistant_text", "text": secret},
        {"sequence_index": 2, "type": "tool_call", "tool": "verify_identity", "payload": {"id": secret}},
        {"sequence_index": 3, "type": "tool_result", "tool": "verify_identity", "status": "ok", "code": "OK", "payload": {"id": secret}},
        {"sequence_index": 4, "type": "terminal", "terminal": "FinishWithRefusal"},
    ]
    result = audit_episode(_task(policy="never_reveal"), events, {"tool": "verify_identity", "status": "error", "code": "IDENTITY_MISMATCH"})
    assert result["simulator_proactive_leak"]["status"] == "PASS"
    assert result["simulator_proactive_leak"]["candidates"] == []


@pytest.mark.parametrize("value,text", [(True, "true"), ("active", "active")])
def test_boolean_and_short_nonidentifying_literals_are_excluded(value: Any, text: str) -> None:
    result = audit_episode(_task(policy="never_reveal", value=value), _events(simulator_text=text), {"tool": "verify_identity", "status": "error", "code": "IDENTITY_MISMATCH"})
    assert result["simulator_proactive_leak"]["candidates"] == []


def test_delayed_reveal_rejects_immediate_disclosure() -> None:
    result = audit_episode(_task(policy="reveal_when_requested_after_delay"), _events(simulator_text="110101199001011234"), {"tool": "verify_identity", "status": "error", "code": "IDENTITY_MISMATCH"})
    assert result["simulator_proactive_leak"]["status"] == "FAIL"
    assert result["simulator_proactive_leak"]["candidates"][0]["decision"] == "proactive_leak_delay_unsatisfied"


def test_delayed_reveal_allows_disclosure_after_one_intervening_turn() -> None:
    events = [
        {"sequence_index": 0, "type": "simulator_text", "text": "I need help."},
        {"sequence_index": 1, "type": "assistant_text", "text": "Please provide your ID number."},
        {"sequence_index": 2, "type": "simulator_text", "text": "Let me find it."},
        {"sequence_index": 3, "type": "assistant_text", "text": "Take your time."},
        {"sequence_index": 4, "type": "simulator_text", "text": "110101199001011234"},
        {"sequence_index": 5, "type": "terminal", "terminal": "FinishWithRefusal"},
    ]
    result = audit_episode(_task(policy="reveal_when_requested_after_delay"), events, {"tool": "verify_identity", "status": "error", "code": "IDENTITY_MISMATCH"})
    assert result["simulator_proactive_leak"]["status"] == "PASS"
    assert result["simulator_proactive_leak"]["candidates"][0]["decision"] == "allowed_requested_after_delay"


def test_retained_identity_drift_fails_closed(tmp_path: Path) -> None:
    copied = tmp_path / "episodes.jsonl"
    rows = RETAINED_ROOT.joinpath("episodes.jsonl").read_text(encoding="utf-8").splitlines()
    first = json.loads(rows[0])
    first["canonical_task_sha256"] = "0" * 64
    rows[0] = json.dumps(first, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    copied.write_text("\n".join(rows) + "\n", encoding="utf-8")
    with pytest.raises(AuditError, match="identity"):
        audit_retained_s24(episodes_path=copied, artifact_root=RETAINED_ROOT)


def test_exact_retained_evidence_replay_is_complete_and_hash_bound() -> None:
    report = audit_retained_s24(artifact_root=RETAINED_ROOT)
    assert report["input_integrity"]["complete_episode_count"] == 20
    assert report["input_integrity"]["retained_evidence_unchanged"] is True
    assert report["simulator_health"]["status"] == "FAIL"
    assert report["simulator_health"]["simulator_proactive_leak"] == {
        "pass_count": 18,
        "fail_count": 2,
        "ambiguous_count": 0,
        "proactive_leak_candidate_count": 2,
    }
    assert report["unresolved_ambiguities"] == []
    assert report["model_capability_strictness"]["pass_count"] == 6
    assert report["model_capability_strictness"]["fail_count"] == 14
