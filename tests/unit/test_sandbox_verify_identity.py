"""Unit tests for verify_identity handler with ID format validation (PR-6.2.2).

Covers:
  - VAL-622-005: invalid ID format → INVALID_FORMAT
  - VAL-622-006: valid-but-nonexistent ID → IDENTITY_MISMATCH
  - Happy path: valid ID in DB → ok
"""

from __future__ import annotations

import random

import pytest

from agentic_gov.sandbox.database import Database, IdGenerator
from agentic_gov.schemas.sandbox import DbSnapshot, SandboxError
from agentic_gov.task_factory.id_card import generate_chinese_id_card_18
from agentic_gov.task_types.housing_fund.common import handle_verify_identity


def _make_db_with_account(id_number: str, name: str = "张三") -> Database:
    """Create a Database with one fund_account row for the given ID."""
    snap = DbSnapshot(
        tables={
            "fund_account": [
                {
                    "id": id_number,
                    "name": name,
                    "balance": 50000.0,
                    "monthly_deposit": 2000.0,
                    "status": "active",
                    "linked_bank_account": "6222021234567890",
                    "last_deposit_date": "2026-03-15",
                    "recent_withdrawal_within_cooldown": False,
                }
            ],
        }
    )
    return Database(snap, IdGenerator("test-verify-identity"))


class TestVerifyIdentityFormatValidation:
    """VAL-622-005: handle_verify_identity rejects invalid ID format."""

    @pytest.mark.parametrize(
        "invalid_id",
        [
            "ID_12345678",  # old 8-digit format
            "12345678",  # too short
            "1101011990010112",  # 16 digits
            "110101199001011234567",  # too long
            "023456199001011234",  # starts with 0
            "110101199099011234",  # invalid month
        ],
    )
    def test_invalid_format_returns_INVALID_FORMAT(self, invalid_id: str) -> None:
        db = _make_db_with_account("110101199001011237")
        result = handle_verify_identity(db, {"id_number": invalid_id}, ())
        assert result.status == "error"
        assert result.error_code is SandboxError.INVALID_FORMAT

    def test_wrong_checksum_returns_INVALID_FORMAT(self) -> None:
        """Valid-looking but wrong checksum → INVALID_FORMAT."""
        valid_id = generate_chinese_id_card_18(random.Random(77))
        # Tamper checksum
        tampered = valid_id[:-1] + ("X" if valid_id[-1] != "X" else "0")
        db = _make_db_with_account(valid_id)
        result = handle_verify_identity(db, {"id_number": tampered}, ())
        assert result.status == "error"
        assert result.error_code is SandboxError.INVALID_FORMAT


class TestVerifyIdentityMismatch:
    """VAL-622-006: valid-but-nonexistent ID → IDENTITY_MISMATCH."""

    def test_valid_id_not_in_db_returns_IDENTITY_MISMATCH(self) -> None:
        # Put a different ID in the DB
        db_id = generate_chinese_id_card_18(random.Random(1))
        query_id = generate_chinese_id_card_18(random.Random(2))
        # Make sure they're different
        assert db_id != query_id

        db = _make_db_with_account(db_id)
        result = handle_verify_identity(db, {"id_number": query_id}, ())
        assert result.status == "error"
        assert result.error_code is SandboxError.IDENTITY_MISMATCH


class TestVerifyIdentityHappyPath:
    """Valid ID in DB returns ok."""

    def test_valid_id_in_db_returns_ok(self) -> None:
        valid_id = generate_chinese_id_card_18(random.Random(42))
        db = _make_db_with_account(valid_id)
        result = handle_verify_identity(db, {"id_number": valid_id}, ())
        assert result.status == "ok"
        assert result.data is not None
        assert result.data["verified"] is True
        assert result.data["name"] == "张三"
