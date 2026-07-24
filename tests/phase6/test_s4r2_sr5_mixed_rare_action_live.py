"""Zero-call checks for the exact mixed rare-action live executor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from phase6.s4r2_sr5_mixed_rare_action_live import (
    EXPECTED_FREEZE_SHA256,
    MixedRareActionLiveError,
    _canonical,
    _require_authorization,
    authorization_receipt,
    write_authorization_receipt,
)


def test_authorization_receipt_is_exact_unsigned_orchestrator_record() -> None:
    receipt = authorization_receipt()
    assert receipt["decision_recorded_by"] == "orchestrator"
    assert receipt["owner_signature"] == "NOT_PRESENT_NOT_FORGED"
    assert receipt["exact_freeze"]["sha256"] == EXPECTED_FREEZE_SHA256
    assert receipt["exact_freeze"]["request_count"] == 50
    assert receipt["provider"] == {
        "model": "deepseek-v4-flash",
        "max_attempts_per_request": 3,
        "absolute_live_attempt_ceiling": 150,
        "scope": "exact frozen live openings and candidate evidence persistence only",
    }


def test_mismatched_receipt_fails_before_dotenv_or_provider(tmp_path: Path) -> None:
    receipt = authorization_receipt()
    receipt["provider"]["absolute_live_attempt_ceiling"] = 151
    path = tmp_path / "bad-receipt.json"
    path.write_bytes(_canonical(receipt))

    with pytest.raises(MixedRareActionLiveError, match="does not match exact"):
        _require_authorization(path)


def test_additive_authorization_receipt_refuses_different_existing_bytes(tmp_path: Path) -> None:
    path = tmp_path / "receipt.json"
    first = write_authorization_receipt(path)
    assert len(first) == 64
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["decision_source"] = "tampered"
    path.write_bytes(_canonical(payload))
    with pytest.raises(MixedRareActionLiveError, match="refusing overwrite"):
        write_authorization_receipt(path)
