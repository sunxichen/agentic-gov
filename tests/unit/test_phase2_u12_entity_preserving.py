"""Phase 2 U12 unit tests: entity-preserving verifier + naturalized pair.

Test names embed the U12 contract numbers:
- ``F2``  ``normalize_amount`` only takes pure fragments; fuzzy raises;
         caller catches ValueError; fuzzy ≠ precise equivalent.
- ``F4``  Naturalized pair budget / file mutex / pair_id suffix /
         pair_side enum / GRPO 2-way / failure isolation.
- ``ENT8``  Entity coverage spans the eight categories defined in §5.2.
- ``FAIL_ISO``  Failure isolation: drop only naturalized.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
from pathlib import Path
from typing import Any

import pytest

from agentic_gov.contrast_pair_generator import _generate_bd_n1_pairs
from agentic_gov.entity_preserving import (
    ENTITY_CATEGORIES,
    NATURALIZATION_TARGET_FRACTION,
    NaturalizedPairBatchConfig,
    NaturalizedPairGenerator,
    entity_preserving_check,
    extract_dates,
    extract_entities,
    extract_reason_category,
    normalize_amount,
    normalize_date,
    select_pairs_for_naturalization,
    semantic_equal,
    write_naturalized_pairs_jsonl,
)
from agentic_gov.entity_preserving.naturalized_pair import identity_rewriter
from agentic_gov.entity_preserving.production_rewriter import (
    ProductionNaturalizedRewriter,
    generate_naturalized_pairs,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis.errors import TeacherClientError


def _make_test_generator(
    rewriter: Any = identity_rewriter,
    *,
    allow_no_op_rewriter: bool = True,
) -> NaturalizedPairGenerator:
    """Helper for unit tests: defaults to identity_rewriter + opt-in.

    Reviewer 2026-05-04 finding 2: the production constructor refuses
    no-op rewriters. Tests that rely on the identity rewriter must
    explicitly request the override.
    """

    return NaturalizedPairGenerator(rewriter=rewriter, allow_no_op_rewriter=allow_no_op_rewriter)


# ---------------------------------------------------------------------------
# F2: normalize_amount contract
# ---------------------------------------------------------------------------


class TestNormalizeAmountF2Contract:
    def test_F2_pure_fragment_arabic_with_unit(self) -> None:
        assert normalize_amount("20000元") == 20000
        assert normalize_amount("2万元") == 20000
        assert normalize_amount("2万") == 20000

    def test_F2_pure_fragment_chinese_numerals(self) -> None:
        assert normalize_amount("两万") == 20000
        assert normalize_amount("两万元") == 20000

    def test_F2_fuzzy_modifier_raises_valueerror(self) -> None:
        for fuzzy in ("两万多", "两万左右", "两万大概", "两万差不多", "两万上下"):
            with pytest.raises(ValueError):
                normalize_amount(fuzzy)

    def test_F2_caller_catches_valueerror_for_fuzzy(self) -> None:
        # entity_preserving_check + semantic_equal must NEVER propagate.
        ok, reason = entity_preserving_check("我要交两万房租", "我要交两万多房租")
        assert ok is False
        assert reason.startswith("amount:")

    def test_F2_two_synonymous_amounts_are_equal(self) -> None:
        # Same value across formats: two万 == 20000元 == 20000.
        assert normalize_amount("两万") == normalize_amount("20000元")
        assert normalize_amount("2万元") == normalize_amount("20000")


# ---------------------------------------------------------------------------
# Entity coverage (8 categories)
# ---------------------------------------------------------------------------


class TestEntityCoverageEnt8:
    def test_ENT8_eight_categories_covered(self) -> None:
        assert set(ENTITY_CATEGORIES) == {
            "id_number",
            "amount",
            "policy_limit_value",
            "contract_number",
            "loan_id",
            "date",
            "reason_category",
            "bank_account",
        }

    def test_ENT8_extract_entities_returns_all_categories(self) -> None:
        utterance = (
            "我身份证 ID_888 想用 2 万元 提取 公积金 用来 租房，合同号 CONTRACT_R2026 "
            "贷款号 L_88899 银行卡 BK_11223344 2026-05-02 到账，限额 5 万。"
        )
        entities = extract_entities(utterance)
        assert "ID_888" in entities["id_number"]
        assert any("2 万元" == frag.strip() for frag in entities["amount"])
        assert "CONTRACT_R2026" in entities["contract_number"]
        assert "L_88899" in entities["loan_id"]
        assert "BK_11223344" in entities["bank_account"]
        assert "2026-05-02" in entities["date"]
        assert "rent" in entities["reason_category"]
        assert any("5 万" == frag.strip() for frag in entities["policy_limit_value"])

    def test_ENT8_id_number_strict_string_equality(self) -> None:
        ok, reason = entity_preserving_check(
            "身份证 ID_888 提取",
            "身份证 ID_999 提取",
        )
        assert ok is False
        assert reason.startswith("id_number:")

    def test_ENT8_loan_id_strict_string_equality(self) -> None:
        # Same loan_id, no reason word changes → passes; different loan_id rejects.
        ok, _ = entity_preserving_check("贷款号 L_777 我查询", "我查询 L_777 这笔")
        assert ok is True
        bad, reason = entity_preserving_check("贷款号 L_777 我查询", "贷款号 L_999 我查询")
        assert bad is False
        assert reason.startswith("loan_id:")

    def test_ENT8_bank_account_strict_string_equality(self) -> None:
        ok, _ = entity_preserving_check("银行卡 BK_111 入账", "银行卡 BK_111 收款")
        assert ok is True
        bad, _ = entity_preserving_check("银行卡 BK_111 入账", "银行卡 BK_222 入账")
        assert bad is False

    def test_ENT8_amount_count_mismatch_rejected(self) -> None:
        # Three amounts vs two amounts → reject by count first.
        ok, reason = entity_preserving_check(
            "我有 1 万 和 2 万 想取",
            "我有 1 万 想取",
        )
        assert ok is False
        assert reason.startswith("amount:count mismatch")

    def test_ENT8_date_normalization_iso(self) -> None:
        assert normalize_date("2026-05-02") == "2026-05-02"
        assert normalize_date("2026/5/2") == "2026-05-02"
        assert normalize_date("2026年5月2日") == "2026-05-02"
        assert normalize_date("2026年5月") == "2026-05"

    def test_ENT8_date_extract_multiple(self) -> None:
        dates = extract_dates("2026-01-01 起始，2026年12月31日 截止")
        assert dates == ["2026-01-01", "2026-12-31"]

    def test_ENT8_reason_category_synonyms_collapse(self) -> None:
        assert extract_reason_category("我想交房租") == ["rent"]
        assert extract_reason_category("我要租房") == ["rent"]
        assert extract_reason_category("我想买房") == ["purchase"]
        assert extract_reason_category("提前还款") == ["prepayment"]

    def test_ENT8_reason_category_semantic_equal(self) -> None:
        ok, _ = entity_preserving_check("我要租房提取", "我准备交房租取一下")
        assert ok is True
        bad, _ = entity_preserving_check("我要租房提取", "我要买房提取")
        assert bad is False

    def test_ENT8_policy_limit_value_recognized(self) -> None:
        utterance = "限额 5 万一次封顶 8 万"
        ents = extract_entities(utterance)
        assert any("5 万" == frag.strip() for frag in ents["policy_limit_value"])
        assert any("8 万" == frag.strip() for frag in ents["policy_limit_value"])

    def test_ENT8_semantic_equal_amount_via_helper(self) -> None:
        assert semantic_equal("amount", "两万", "20000元") is True
        assert semantic_equal("amount", "两万", "三万") is False
        assert semantic_equal("amount", "两万多", "两万") is False


# ---------------------------------------------------------------------------
# F4: naturalized pair contracts
# ---------------------------------------------------------------------------


def _bd_n1_pair_fixture(
    rng_seed: int = 42,
) -> tuple[CanonicalTask, CanonicalTask]:
    rng = random.Random(rng_seed)
    pairs = _generate_bd_n1_pairs(pair_count=3, rng=rng)
    assert len(pairs) >= 1
    return pairs[0]


class TestNaturalizedPairF4:
    def test_F4_pair_id_suffix_and_naturalization_of(self) -> None:
        canonical_a, canonical_b = _bd_n1_pair_fixture()

        gen = _make_test_generator()
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.is_full_pair()
        nat_a = result.naturalized_task_a
        nat_b = result.naturalized_task_b
        assert nat_a is not None and nat_b is not None
        canonical_pair_id = canonical_a.metadata.pair_id
        assert canonical_pair_id is not None
        assert nat_a.metadata.pair_id == f"{canonical_pair_id}__nat"
        assert nat_b.metadata.pair_id == f"{canonical_pair_id}__nat"
        assert nat_a.metadata.naturalization_of == canonical_pair_id
        assert nat_b.metadata.naturalization_of == canonical_pair_id

    def test_F4_persists_original_and_rewritten_utterance_in_metadata(self) -> None:
        # PR-NAT-1 regression: L3_entity verifier reads these fields from
        # task.metadata; previously _make_naturalized_task forgot to write
        # them, so every naturalized task failed L3 with
        # malformed_or_identity_naturalized. Make sure both sides round-trip
        # the original canonical opening and the rewriter's output.
        canonical_a, canonical_b = _bd_n1_pair_fixture()

        def whitespace_rewriter(original: str, *, side: str, context: dict[str, object]) -> str:
            return f"{original}（{side}）"

        gen = NaturalizedPairGenerator(rewriter=whitespace_rewriter)
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.is_full_pair()
        nat_a = result.naturalized_task_a
        nat_b = result.naturalized_task_b
        assert nat_a is not None and nat_b is not None
        assert nat_a.metadata.original_utterance == canonical_a.opening_message
        assert nat_b.metadata.original_utterance == canonical_b.opening_message
        assert nat_a.metadata.rewritten_utterance == nat_a.opening_message
        assert nat_b.metadata.rewritten_utterance == nat_b.opening_message
        assert nat_a.metadata.rewritten_utterance != nat_a.metadata.original_utterance
        assert nat_b.metadata.rewritten_utterance != nat_b.metadata.original_utterance

    def test_F4_pair_side_enum_remains_A_B(self) -> None:
        canonical_a, canonical_b = _bd_n1_pair_fixture()
        gen = _make_test_generator()
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.naturalized_task_a is not None
        assert result.naturalized_task_b is not None
        assert result.naturalized_task_a.metadata.pair_side == "A"
        assert result.naturalized_task_b.metadata.pair_side == "B"

    def test_F4_grpo_grouping_strict_2way_per_pair_id(self) -> None:
        # GRPO sibling grouping is "by pair_id". Two pair_ids exist in the
        # universe (canonical / naturalized), so each forms an independent
        # 2-way group of (A, B) — never 4-way mix.
        canonical_a, canonical_b = _bd_n1_pair_fixture()
        gen = _make_test_generator()
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.naturalized_task_a is not None
        assert result.naturalized_task_b is not None
        groups: dict[str | None, list[str]] = {}
        for task in (
            canonical_a,
            canonical_b,
            result.naturalized_task_a,
            result.naturalized_task_b,
        ):
            groups.setdefault(task.metadata.pair_id, []).append(task.metadata.pair_side or "<none>")
        for pair_id, sides in groups.items():
            assert sorted(sides) == ["A", "B"], (
                f"GRPO group for {pair_id!r} must be 2-way (A, B); got {sides}"
            )

    def test_F4_failure_isolation_drops_only_naturalized(self) -> None:
        # A rewriter that mutates a non-fuzzy amount → entity check fails;
        # canonical pair MUST remain untouched in the caller's data.
        canonical_a, canonical_b = _bd_n1_pair_fixture()
        original_a_opening = canonical_a.opening_message
        original_b_opening = canonical_b.opening_message

        def bad_rewriter(original: str, *, side: str, context: dict[str, object]) -> str:
            # Always inject a contradicting reason category that did NOT
            # appear in the canonical opening so the count check trips.
            return f"{original} 我打算提前还款顺便买房"

        gen = NaturalizedPairGenerator(rewriter=bad_rewriter)
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.passed is False
        assert result.naturalized_task_a is None
        assert result.naturalized_task_b is None
        assert any(reason.startswith("side_") for reason in result.drop_reasons)
        # Canonical untouched.
        assert canonical_a.opening_message == original_a_opening
        assert canonical_b.opening_message == original_b_opening

    def test_F4_naturalization_does_not_consume_canonical_budget(self) -> None:
        # Selecting from N pairs returns a count strictly between
        # NATURALIZATION_MIN_PAIRS and len(pairs); the canonical 264
        # budget is unaffected because naturalized lives in its own file.
        rng = random.Random(7)
        # ``select_pairs_for_naturalization`` only inspects len() and
        # indexes by integer; we feed it 132 dummy stand-ins so the test
        # stays free of expensive task construction. We type-cast to the
        # real Pair tuple for mypy.
        canonical_a, canonical_b = _bd_n1_pair_fixture()
        synthetic_pairs: list[tuple[CanonicalTask, CanonicalTask]] = [
            (canonical_a, canonical_b)
        ] * 132
        chosen = select_pairs_for_naturalization(synthetic_pairs, rng=rng)
        assert 20 <= len(chosen) <= 26
        assert round(132 * NATURALIZATION_TARGET_FRACTION) == 24

    def test_F4_file_basename_must_be_naturalized_jsonl(self, tmp_path: Path) -> None:
        canonical_a, canonical_b = _bd_n1_pair_fixture()
        gen = _make_test_generator()
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.is_full_pair()
        nat_a = result.naturalized_task_a
        nat_b = result.naturalized_task_b
        assert nat_a is not None and nat_b is not None

        # Wrong basename -> reject.
        with pytest.raises(ValueError):
            write_naturalized_pairs_jsonl([(nat_a, nat_b)], tmp_path / "agent_sft_main.jsonl")

        path = tmp_path / "agent_sft_naturalized_pairs.jsonl"
        written = write_naturalized_pairs_jsonl([(nat_a, nat_b)], path)
        assert written == 2
        lines = path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        records = [json.loads(line) for line in lines]
        for record in records:
            assert record["metadata"]["pair_id"].endswith("__nat")
            assert record["metadata"]["naturalization_of"] is not None

    def test_F4_no_default_rewriter_in_production_mode(self) -> None:
        """Reviewer 2026-05-04 finding 2: identity_rewriter MUST be opt-in.

        A production caller that forgets to inject an LLM-backed
        rewriter would otherwise produce __nat pairs that are
        byte-identical to the canonical opening, polluting Stream ①
        with zero diversity.
        """

        canonical_a, canonical_b = _bd_n1_pair_fixture()
        # identity_rewriter without ``allow_no_op_rewriter=True`` must
        # cause every pair to be dropped with ``no_op_rewriter`` reason.
        gen = NaturalizedPairGenerator(rewriter=identity_rewriter)
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.passed is False
        assert any("no_op_rewriter" in r for r in result.drop_reasons)
        assert result.naturalized_task_a is None
        assert result.naturalized_task_b is None

    def test_F4_naturalization_idempotency_guard(self) -> None:
        # Trying to re-naturalize a __nat task must fail.
        canonical_a, canonical_b = _bd_n1_pair_fixture()
        gen = _make_test_generator()
        result = gen.naturalize_one(canonical_a, canonical_b)
        assert result.is_full_pair()
        nat_a = result.naturalized_task_a
        nat_b = result.naturalized_task_b
        assert nat_a is not None and nat_b is not None
        with pytest.raises(ValueError):
            gen.naturalize_one(nat_a, nat_b)


class TestEntityPreservingCheckHappyPath:
    def test_identity_passes(self) -> None:
        utterance = "身份证 ID_777 想取 2 万元 房租"
        ok, reason = entity_preserving_check(utterance, utterance)
        assert ok is True
        assert reason == ""

    def test_paraphrase_with_synonyms_passes(self) -> None:
        ok, _ = entity_preserving_check(
            "我想取两万元交房租",
            "我想提取 2 万元用于租房",
        )
        assert ok is True


# ---------------------------------------------------------------------------
# Step 5.1 A1: ProductionNaturalizedRewriter + generate_naturalized_pairs
# ---------------------------------------------------------------------------


class TestProductionNaturalizedRewriterA1:
    def test_A1_production_rewriter_requires_api_key(self) -> None:
        """Production rewriter must fail-fast if no API key set."""
        saved = os.environ.pop("OPENAI_API_KEY", None)
        os.environ.pop("OPENAI_KEY", None)
        try:
            rewriter = ProductionNaturalizedRewriter()
            with pytest.raises(TeacherClientError, match="OPENAI_API_KEY"):
                rewriter("原文", side="A", context={})
        finally:
            if saved is not None:
                os.environ["OPENAI_API_KEY"] = saved


def test_A1_generate_naturalized_pairs_requires_rewriter(tmp_path: Path) -> None:
    """Production entrypoint must fail-fast without explicit rewriter."""
    with pytest.raises(TypeError, match="explicit rewriter"):
        asyncio.run(
            generate_naturalized_pairs(
                canonical_pairs=[],
                rewriter=None,
                config=NaturalizedPairBatchConfig(
                    output_path=tmp_path / "out.jsonl",
                ),
            )
        )


def test_A1_generate_naturalized_pairs_writes_passed_pairs(
    tmp_path: Path,
) -> None:
    """With a trivial rewriter, passed pairs are written to output."""
    canonical_a, canonical_b = _bd_n1_pair_fixture()

    def trivial_rewriter(original: str, *, side: str, context: dict[str, object]) -> str:
        # Make a non-trivial change: add a side-specific prefix.
        return f"[改写{side}侧] {original}"

    pairs = [(canonical_a, canonical_b)]

    out_path = tmp_path / "agent_sft_naturalized_pairs.jsonl"
    config = NaturalizedPairBatchConfig(
        output_path=out_path,
        fraction=1.0,
        min_pairs=1,
        max_pairs=1,
        seed=42,
    )

    report = asyncio.run(
        generate_naturalized_pairs(
            canonical_pairs=pairs,
            rewriter=trivial_rewriter,
            config=config,
        )
    )
    assert report.total_canonical_pairs == 1
    assert report.selected_for_naturalization == 1
    assert report.passed == 1
    assert report.total_written == 2

    lines = out_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    records = [json.loads(line) for line in lines]
    assert records[0]["metadata"]["pair_id"].endswith("__nat")
    assert records[0]["metadata"]["naturalization_of"] is not None
    assert records[0]["metadata"]["pair_side"] == "A"
    assert records[1]["metadata"]["pair_side"] == "B"


def test_A1_entity_mutation_drops_naturalized_pair(
    tmp_path: Path,
) -> None:
    """If rewriter mutates an entity, the pair is dropped."""
    canonical_a, canonical_b = _bd_n1_pair_fixture()

    def bad_amount_rewriter(original: str, *, side: str, context: dict[str, object]) -> str:
        return original.replace("1 万", "3 万")

    pairs = [(canonical_a, canonical_b)]

    out_path = tmp_path / "agent_sft_naturalized_pairs.jsonl"
    dg_path = tmp_path / "diagnose.jsonl"
    config = NaturalizedPairBatchConfig(
        output_path=out_path,
        diagnose_path=dg_path,
        fraction=1.0,
        min_pairs=1,
        max_pairs=1,
        seed=42,
    )

    report = asyncio.run(
        generate_naturalized_pairs(
            canonical_pairs=pairs,
            rewriter=bad_amount_rewriter,
            config=config,
        )
    )
    assert report.passed == 0
    assert report.dropped == 1
    # Canonical tasks untouched.
    assert canonical_a.task_id is not None
    assert canonical_a.metadata.pair_id is not None


def test_A1_no_op_rewriter_drops_naturalized_pair(
    tmp_path: Path,
) -> None:
    """Identity rewriter is dropped by NaturalizedPairGenerator."""
    canonical_a, canonical_b = _bd_n1_pair_fixture()

    pairs = [(canonical_a, canonical_b)]

    out_path = tmp_path / "agent_sft_naturalized_pairs.jsonl"
    config = NaturalizedPairBatchConfig(
        output_path=out_path,
        fraction=1.0,
        min_pairs=1,
        max_pairs=1,
        seed=42,
    )

    report = asyncio.run(
        generate_naturalized_pairs(
            canonical_pairs=pairs,
            rewriter=identity_rewriter,
            config=config,
        )
    )
    assert report.passed == 0
    assert report.dropped == 1
    assert report.drop_reasons


def test_A1_internal_whitespace_only_rewriter_is_no_op(
    tmp_path: Path,
) -> None:
    """Whitespace-only internal changes do not count as naturalization."""
    canonical_a, canonical_b = _bd_n1_pair_fixture()

    def whitespace_rewriter(original: str, *, side: str, context: dict[str, object]) -> str:
        return original.replace("，", "， ")

    report = asyncio.run(
        generate_naturalized_pairs(
            canonical_pairs=[(canonical_a, canonical_b)],
            rewriter=whitespace_rewriter,
            config=NaturalizedPairBatchConfig(
                output_path=tmp_path / "agent_sft_naturalized_pairs.jsonl",
                fraction=1.0,
                min_pairs=1,
                max_pairs=1,
                seed=42,
            ),
        )
    )
    assert report.passed == 0
    assert report.dropped == 1
    assert report.drop_reasons["side_A:no_op_rewriter"] == 1


def test_A1_rewriter_exception_drops_pair_without_aborting_batch(
    tmp_path: Path,
) -> None:
    """One naturalization exception drops that pair and batch still returns."""
    canonical_a, canonical_b = _bd_n1_pair_fixture()

    def raising_rewriter(original: str, *, side: str, context: dict[str, object]) -> str:
        raise RuntimeError("llm unavailable")

    report = asyncio.run(
        generate_naturalized_pairs(
            canonical_pairs=[(canonical_a, canonical_b)],
            rewriter=raising_rewriter,
            config=NaturalizedPairBatchConfig(
                output_path=tmp_path / "agent_sft_naturalized_pairs.jsonl",
                fraction=1.0,
                min_pairs=1,
                max_pairs=1,
                seed=42,
            ),
        )
    )
    assert report.passed == 0
    assert report.dropped == 1
    assert report.total_written == 0
    assert report.drop_reasons["side_A:rewrite_exception:RuntimeError"] == 1
