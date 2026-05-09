"""Unit tests for id_card.py (PR-6.2.2: 18-digit Chinese ID card).

Covers:
  - generate_chinese_id_card_18() bulk validity
  - is_valid_chinese_id_card() rejection of invalid inputs
  - generate_other_chinese_id_card_18() distinct-from-exclude
  - Checksum edge case: 18th char is 'X'
  - VAL-622-003: sample_user_profile() produces 18-digit IDs
  - VAL-622-004: All DB fields use 18-digit IDs consistently
  - VAL-622-007: User prompt v1.1 does NOT contain old ID rule
"""

from __future__ import annotations

import random
from typing import Any

import pytest

from agentic_gov.task_factory.id_card import (
    generate_chinese_id_card_18,
    generate_other_chinese_id_card_18,
    is_valid_chinese_id_card,
)

# ── generate_chinese_id_card_18 ────────────────────────────────────────

class TestGenerateChineseIdCard18:
    """VAL-622-001: generate_chinese_id_card_18 produces valid 18-digit IDs."""

    def test_bulk_1000_all_valid(self) -> None:
        rng = random.Random(42)
        for _ in range(1000):
            s = generate_chinese_id_card_18(rng)
            assert len(s) == 18, f"wrong length: {s!r}"
            assert is_valid_chinese_id_card(s), f"invalid ID: {s!r}"

    def test_checksum_X_produces(self) -> None:
        """At least one generated ID should end with 'X' over 10k tries."""
        rng = random.Random(7)
        has_x = False
        for _ in range(10000):
            s = generate_chinese_id_card_18(rng)
            if s[-1] == "X":
                has_x = True
                assert is_valid_chinese_id_card(s)
                break
        assert has_x, "no ID with checksum=X generated in 10k tries"

    def test_deterministic_with_seeded_rng(self) -> None:
        rng1 = random.Random(123)
        rng2 = random.Random(123)
        assert generate_chinese_id_card_18(rng1) == generate_chinese_id_card_18(rng2)

    def test_different_seeds_produce_different_ids(self) -> None:
        id1 = generate_chinese_id_card_18(random.Random(1))
        id2 = generate_chinese_id_card_18(random.Random(2))
        assert id1 != id2


# ── is_valid_chinese_id_card ───────────────────────────────────────────

class TestIsValidChineseIdCard:
    """VAL-622-002: is_valid_chinese_id_card rejects invalid IDs."""

    @pytest.mark.parametrize(
        "invalid_id,reason",
        [
            ("", "empty string"),
            ("12345", "too short"),
            ("1234567890123456789", "too long (19 chars)"),
            ("023456199001011234", "starts with 0"),
            ("11010119900101123", "17 digits"),
            ("ID_12345678", "ID_ prefix format"),
            ("11010119900101123X", "X in first 17 chars position 16"),
            ("110101199099011234", "invalid month 99"),
            ("110101199001411234", "invalid day 41"),
            ("110101199002301234", "Feb 30 impossible"),
        ],
    )
    def test_invalid_inputs_rejected(self, invalid_id: str, reason: str) -> None:
        assert not is_valid_chinese_id_card(invalid_id), (
            f"should reject {reason}: {invalid_id!r}"
        )

    def test_wrong_checksum_rejected(self) -> None:
        """Tamper with the last digit of a valid ID → invalid."""
        rng = random.Random(99)
        valid = generate_chinese_id_card_18(rng)
        # Change last char to something different
        tampered = valid[:-1] + ("X" if valid[-1] != "X" else "0")
        assert not is_valid_chinese_id_card(tampered)

    def test_valid_generated_id_accepted(self) -> None:
        rng = random.Random(55)
        s = generate_chinese_id_card_18(rng)
        assert is_valid_chinese_id_card(s)

    def test_known_gb11643_valid_id(self) -> None:
        """Accept a public GB 11643 example with standard mod-11 checksum."""
        assert is_valid_chinese_id_card("11010519491231002X")

    def test_old_self_consistent_checksum_mapping_rejected(self) -> None:
        """Reject IDs that only pass the pre-fix non-GB checksum mapping."""
        assert not is_valid_chinese_id_card("110101199001011235")

    def test_known_valid_id(self) -> None:
        """Manually computed known-valid ID for 110101 + 19900101 + 123 + checksum."""
        # 11010119900101123 + checksum
        from agentic_gov.task_factory.id_card import _compute_check_char
        prefix = "11010119900101123"
        check = _compute_check_char(prefix)
        full = prefix + check
        assert is_valid_chinese_id_card(full)


# ── generate_other_chinese_id_card_18 ──────────────────────────────────

class TestGenerateOtherChineseIdCard18:
    """generate_other produces a distinct valid ID from exclude."""

    def test_distinct_from_exclude(self) -> None:
        rng = random.Random(10)
        original = generate_chinese_id_card_18(rng)
        other = generate_other_chinese_id_card_18(rng, exclude=original)
        assert other != original
        assert is_valid_chinese_id_card(other)

    def test_other_also_valid(self) -> None:
        rng = random.Random(20)
        exclude = generate_chinese_id_card_18(rng)
        for _ in range(50):
            other = generate_other_chinese_id_card_18(rng, exclude=exclude)
            assert is_valid_chinese_id_card(other)


# ── VAL-622-003: sample_user_profile produces 18-digit IDs ────────────

class TestSampleUserProfile18DigitIds:
    """sample_user_profile() now produces 18-digit valid Chinese IDs."""

    def test_sample_user_profile_id_is_18_digit(self) -> None:
        from agentic_gov.task_factory.core import sample_user_profile

        rng = random.Random(42)
        profile, _gender = sample_user_profile(
            "account_balance_query", "DC-01", {"age_group": "middle_30_50"}, rng=rng
        )
        id_number = profile["id_number"]
        assert not id_number.startswith("ID_"), f"old ID_ format: {id_number!r}"
        assert is_valid_chinese_id_card(id_number), f"invalid 18-digit ID: {id_number!r}"

    def test_sample_user_profile_id_not_old_format(self) -> None:
        from agentic_gov.task_factory.core import sample_user_profile

        rng = random.Random(100)
        for _ in range(50):
            profile, _ = sample_user_profile(
                "withdrawal_for_rent", "DC-02", {"age_group": "young_18_30"}, rng=rng
            )
            assert not profile["id_number"].startswith("ID_")


# ── VAL-622-004: All DB fields use 18-digit IDs ───────────────────────

class TestDbFields18DigitIds:
    """All DB id fields across all tables use valid 18-digit IDs."""

    def test_derive_db_init_state_all_id_fields_valid(self) -> None:
        from agentic_gov.task_factory.core import build_core_derivation

        rng = random.Random(33)
        for task_type in (
            "account_balance_query",
            "withdrawal_for_rent",
            "withdrawal_for_purchase",
            "loan_repayment_query",
        ):
            concept = {
                "account_balance_query": "DC-01",
                "withdrawal_for_rent": "DC-02",
                "withdrawal_for_purchase": "DC-03",
                "loan_repayment_query": "DC-04",
            }[task_type]
            persona = {"age_group": "middle_30_50"}
            task = build_core_derivation(task_type, concept, persona, rng=rng)
            db = task.db_init_state

            # fund_account.id
            for row in db["tables"]["fund_account"]:
                assert is_valid_chinese_id_card(row["id"]), (
                    f"fund_account.id invalid: {row['id']!r} for {task_type}"
                )

            # loan_records.id_number
            for row in db["tables"].get("loan_records", []):
                assert is_valid_chinese_id_card(row["id_number"]), (
                    f"loan_records.id_number invalid: {row['id_number']!r}"
                )

            # purchase_contracts.buyer_id_number
            for row in db["tables"].get("purchase_contracts", []):
                assert is_valid_chinese_id_card(row["buyer_id_number"]), (
                    f"purchase_contracts.buyer_id_number invalid: "
                    f"{row['buyer_id_number']!r}"
                )


# ── VAL-622-007: User prompt v1.1 does NOT contain old ID rule ─────────

class TestUserPromptV11NoOldIdRule:
    """Rendered user v1.1 prompt must not contain old ID_12345678 rule."""

    def test_user_v11_no_old_id_rule(self) -> None:
        from agentic_gov.synthesis.prompt_renderer import render_user_prompt

        rng = random.Random(42)
        from agentic_gov.task_factory.entrypoints import build_task

        task = build_task(
            task_type="account_balance_query",
            concept_id="DC-01",
            persona={"age_group": "middle_30_50"},
            rng=rng,
        )
        # Create empty turns list
        turns: list[Any] = []
        rendered = render_user_prompt(
            task=task, turns=turns, template_version="v1.1"
        )
        assert "ID_12345678" not in rendered, (
            "user v1.1 should not contain old ID_12345678 rule"
        )
        assert "不要改成 18 位身份证号" not in rendered, (
            "user v1.1 should not contain old 'do not convert to 18-digit' rule"
        )
