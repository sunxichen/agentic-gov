from __future__ import annotations

import hashlib
import json

from phase6.sr6_c0_c15_formal_preflight import (
    EXPECTED_MANIFEST_SHA256,
    FORMAL_EXPOSURES,
    FORMAL_ROLLOUTS,
    build_report,
    write_evidence,
)


def test_formal_audit_is_deterministic_and_remains_blocked(tmp_path):
    report, schedule = build_report()

    assert report["status"] == "BLOCKED_PENDING_OWNER_P0_POLICY_EXCEPTION_OR_REPLACEMENT_HASH_BOUND_PACKET"
    assert report["manifest"]["sha256"] == EXPECTED_MANIFEST_SHA256
    assert len(schedule) == FORMAL_EXPOSURES == 120
    assert report["schedule"]["rollouts"] == FORMAL_ROLLOUTS == 960
    assert [row["prepared_candidate_id"] for row in schedule[80:]] == [
        row["prepared_candidate_id"] for row in schedule[:40]
    ]
    assert report["schedule"]["actions"] == {
        "Escalate": 31,
        "Finish": 58,
        "FinishWithRefusal": 31,
    }
    assert report["schedule"]["abf_account_balance_query_x_finish"] == 0
    assert report["smoke_audit"]["AF"] == 0.025
    assert report["smoke_audit"]["AP"] == 0.05
    assert report["formal_contract_audit"]["curriculum_nonzero"]["pass"] is False
    assert report["formal_contract_audit"]["route_role_shares"]["pass"] is False

    hashes = write_evidence(tmp_path)
    saved = json.loads((tmp_path / "formal_preflight.json").read_text())
    assert saved["schedule"]["sha256"] == hashlib.sha256(
        (tmp_path / "range80_c0_c15_audit_schedule.jsonl").read_bytes()
    ).hexdigest()
    assert "hashes.json" in hashes
