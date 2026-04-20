"""Unit tests for `sandbox.database.Database` and `IdGenerator`."""

from __future__ import annotations

import pytest

from agentic_gov.sandbox.database import Database, IdGenerator
from agentic_gov.schemas.sandbox import DbSnapshot


def _fresh_db() -> Database:
    snap = DbSnapshot(
        tables={
            "fund_account": [{"id": "ID1", "name": "A", "balance": 100.0, "status": "active"}],
            "withdrawal_applications": [],
        }
    )
    return Database(snap, id_generator=IdGenerator(seed="task-1"))


def test_id_generator_is_monotonic():
    g = IdGenerator(seed="t")
    assert g.next("APP") == "APP_00001"
    assert g.next("APP") == "APP_00002"
    assert g.next("PPA") == "PPA_00001"
    assert g.peek("APP") == 2


def test_get_and_find_one_are_deep_copies():
    db = _fresh_db()
    row = db.find_one("fund_account", id="ID1")
    assert row is not None
    row["balance"] = -999  # mutate copy only
    again = db.find_one("fund_account", id="ID1")
    assert again is not None
    assert again["balance"] == 100.0


def test_insert_allocates_auto_id_only_for_listed_tables():
    db = _fresh_db()
    new = db.insert(
        "withdrawal_applications",
        {"id_number": "ID1", "reason": "rent", "amount": 10.0},
    )
    assert new["application_id"] == "APP_00001"
    assert new["reason"] == "rent"


def test_insert_rejects_caller_supplied_auto_pk():
    db = _fresh_db()
    with pytest.raises(ValueError, match="allocates IDs atomically"):
        db.insert(
            "withdrawal_applications",
            {"application_id": "APP_99999", "reason": "rent", "amount": 10.0},
        )


def test_id_not_consumed_when_insert_is_never_called():
    """v1.3 contract: IDs only advance on successful insert()."""
    db = _fresh_db()
    # First call that would "fail validation" in a handler: just don't call insert.
    # Second call: do insert -> should get APP_00001 (sequence untouched).
    new = db.insert(
        "withdrawal_applications",
        {"id_number": "ID1", "reason": "rent", "amount": 10.0},
    )
    assert new["application_id"] == "APP_00001"


def test_update_and_change_log_recorded():
    db = _fresh_db()
    n = db.update("fund_account", {"id": "ID1"}, balance=42.0)
    assert n == 1
    row = db.find_one("fund_account", id="ID1")
    assert row is not None
    assert row["balance"] == 42.0
    log = db.change_log
    assert any(e["op"] == "update" and e["table"] == "fund_account" for e in log)


def test_snapshot_is_independent_from_live_db():
    db = _fresh_db()
    snap = db.snapshot()
    db.update("fund_account", {"id": "ID1"}, balance=0.0)
    assert snap.tables["fund_account"][0]["balance"] == 100.0
