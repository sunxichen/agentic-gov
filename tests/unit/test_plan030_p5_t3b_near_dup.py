"""Tests for the Plan 030 P5-T3B near-duplicate gate.

Covers, fail-closed:
1. normalization (surface stripping only: greetings/politeness/kinship/values;
   business vocabulary preserved);
2. 3-gram Jaccard + frozen vector cosine metric sanity;
3. gate rules: raw dup, normalized-dup cap, cross-skeleton normalized dup,
   similarity reject, review-rule reject, cross-split reject;
4. calibration on a synthetic pilot: a known template group (greeting-swap
   twins) must be caught at the frozen threshold, a diverse pair must not.
"""

from __future__ import annotations

import json
from pathlib import Path

import phase6.plan030_p5_t3b_near_dup as nd
import pytest


def _row(
    task_id: str,
    text: str,
    *,
    split: str = "train",
    skeleton: str = "sk_0",
    cap: int = 7,
    speech: str = "direct_handle",
    discourse: str = "business_first",
    register: str = "formal",
    content: int = 0,
    behavior: str = "",
    auth: str = "",
) -> nd.AcceptedRow:
    return nd.AcceptedRow(
        task_id=task_id,
        cell_key="account_balance_query×Finish",
        level="L1",
        split=split,
        opening_text=text,
        normalized_text=nd.normalize_opening(text),
        skeleton_id=skeleton,
        usage_cap=cap,
        semantic_signature=nd.semantic_signature(
            {
                "speech_act": speech,
                "discourse_order": discourse,
                "slot_layout": "L1",
                "trigger": "standard",
                "register": register,
                "behavior": behavior,
                "auth_stance": auth,
                "content_variant": content,
            }
        ),
        family_id=f"fam_{task_id}",
        speech_act=speech,
        discourse_order=discourse,
        register=register,
        content_variant=content,
        behavior=behavior,
        auth_stance=auth,
    )


@pytest.fixture(scope="module")
def space() -> nd.FrozenVectorSpace:
    corpus = [
        "我想查询公积金账户余额我的身份证号是{id}",
        "我想咨询公积金贷款还款的事情",
        "我想办理公积金租房提取提取金额是{amt}元",
        "我想办理公积金购房提取合同号是{contract}",
        "我替我父亲办理他身份证号是{id}我是代办",
        "同志我想查查公积金账户还剩多少钱",
        "您好我想问问公积金贷款还款的事怎么办",
    ]
    return nd.FrozenVectorSpace.build(corpus)


class TestNormalization:
    def test_strips_greetings_politeness_punctuation(self) -> None:
        text = "您好，麻烦您帮我看看我的公积金账户余额。"
        norm = nd.normalize_opening(text)
        assert "您好" not in norm
        assert "麻烦" not in norm
        assert "，" not in norm
        assert "公积金账户余额" in norm

    def test_placeholders_values_and_kinship(self) -> None:
        norm = nd.normalize_opening(
            "我替我父亲办，他身份证号是420102197505033587，提取金额是50000元。"
        )
        assert "{kin}" in norm
        assert "{id}" in norm
        assert "{amt}" in norm
        assert "420102197505033587" not in norm

    def test_business_vocabulary_preserved(self) -> None:
        norm = nd.normalize_opening("您好，我想咨询公积金贷款还款的事情。")
        for token in ("咨询", "公积金", "贷款", "还款"):
            assert token in norm

    def test_kinship_only_swaps_collapse(self) -> None:
        a = nd.normalize_opening("您好，我替我父亲想查一下公积金账户，我是代办。")
        b = nd.normalize_opening("您好，我替我母亲想查一下公积金账户，我是代办。")
        assert a == b

    def test_distinct_structures_stay_distinct(self) -> None:
        a = nd.normalize_opening("我想查询公积金账户余额，我的身份证号是610102200403202095。")
        b = nd.normalize_opening("我父亲住院了，我替他来查一下账户，他的身份证号是420102197505033587。")
        assert a != b
        assert nd.trigram_jaccard(a, b) < 0.6


class TestMetrics:
    def test_jaccard_identical(self, space: nd.FrozenVectorSpace) -> None:
        assert nd.trigram_jaccard("abcde", "abcde") == 1.0

    def test_jaccard_disjoint(self, space: nd.FrozenVectorSpace) -> None:
        assert nd.trigram_jaccard("abcdef", "ghijkl") == 0.0

    def test_cosine_identical(self, space: nd.FrozenVectorSpace) -> None:
        assert space.cosine("我想查询公积金账户余额", "我想查询公积金账户余额") == pytest.approx(1.0)

    def test_cosine_distinct(self, space: nd.FrozenVectorSpace) -> None:
        assert space.cosine("我想查询公积金账户余额", "我父亲住院了替他来办") < 0.85

    def test_vector_snapshot_roundtrip(self, tmp_path: Path, space: nd.FrozenVectorSpace) -> None:
        path = tmp_path / "vector_snapshot.json"
        path.write_text(json.dumps(space.to_snapshot(), ensure_ascii=False), encoding="utf-8")
        loaded = nd.FrozenVectorSpace.from_snapshot(path)
        assert loaded.corpus_sha256 == space.corpus_sha256
        text = "我想查询公积金账户余额"
        assert loaded.cosine(text, text) == pytest.approx(1.0)


class TestGate:
    def test_raw_dup_rejected(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        gate.register(_row("a", "我想查询公积金账户余额"))
        verdict = gate.check(_row("b", "我想查询公积金账户余额"))
        assert not verdict.ok
        assert verdict.reason == "raw_dup"

    def test_normalized_dup_within_cap_allowed(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        gate.register(_row("a", "您好，我想查询公积金账户余额，谢谢。"))
        verdict = gate.check(_row("b", "同志，我想查询公积金账户余额，麻烦您了。"))
        assert verdict.ok

    def test_normalized_dup_cap_exceeded(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        variants = (
            "您好，我想查询公积金账户余额，谢谢。",
            "同志，我想查询公积金账户余额，谢谢。",
            "师傅，我想查询公积金账户余额，谢谢。",
            "早上好，我想查询公积金账户余额，谢谢。",
            "您好啊，我想查询公积金账户余额，谢谢。",
            "你好呀，我想查询公积金账户余额，谢谢。",
            "您好，我想查询公积金账户余额，感谢。",
        )
        for i, variant in enumerate(variants):
            gate.register(_row(f"a{i}", variant))
        verdict = gate.check(_row("b", "你好，我想查询公积金账户余额，谢谢。"))
        assert not verdict.ok
        assert verdict.reason == "normalized_dup_cap"

    def test_cross_skeleton_normalized_dup(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        gate.register(_row("a", "您好，我想查询公积金账户余额，谢谢。", skeleton="sk_a"))
        verdict = gate.check(
            _row("b", "同志，我想查询公积金账户余额，麻烦您了。", skeleton="sk_b")
        )
        assert not verdict.ok
        assert verdict.reason == "normalized_dup_cross_skeleton"

    def test_similarity_reject(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        gate.register(
            _row(
                "a",
                "您好，我想查询公积金账户余额，我的身份证号是610102200403202095。",
                skeleton="sk_a",
            )
        )
        verdict = gate.check(
            _row(
                "b",
                "您好，我想查询公积金账户余额，我的身份证号是420102197505033587。",
                skeleton="sk_b",
            )
        )
        assert not verdict.ok
        assert verdict.reason in {"similarity_reject", "normalized_dup_cross_skeleton"}

    def test_review_rule_reject_same_frame(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        # near-identical frame in the review band, same axes -> rule reject
        gate.register(
            _row(
                "a",
                "您好，我想查询公积金账户余额，谢谢。最近在核对家里的开销。",
                skeleton="sk_a",
                content=1,
            )
        )
        verdict = gate.check(
            _row(
                "b",
                "您好，我想查询公积金账户余额，多谢。最近在核对家里的开销。",
                skeleton="sk_b",
                content=1,
            )
        )
        assert not verdict.ok
        assert verdict.reason in {
            "review_rule_reject",
            "similarity_reject",
            "normalized_dup_cross_skeleton",
            "semantic_sig_dup",
        }

    def test_review_band_allowed_for_distinct_content(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        gate.register(
            _row(
                "a",
                "您好，我想查询公积金账户余额，麻烦您了。最近在核对家里的开销。",
                skeleton="sk_a",
                content=1,
            )
        )
        verdict = gate.check(
            _row(
                "b",
                "您好，我想查询公积金账户余额，麻烦您了。想核实一下单位缴存情况。",
                skeleton="sk_b",
                content=2,
            )
        )
        # distinct content skeletons in the review band are allowed (logged)
        assert verdict.ok

    def test_cross_split_reject(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        gate.register(
            _row(
                "a",
                "您好，我想查询公积金账户余额，我的身份证号是610102200403202095。",
                split="train",
                skeleton="sk_a",
            )
        )
        verdict = gate.check(
            _row(
                "b",
                "您好，我想查询公积金账户余额，我的身份证号是420102197505033587。",
                split="holdout",
                skeleton="sk_b",
            )
        )
        assert not verdict.ok
        assert verdict.reason in {"cross_split_reject", "similarity_reject", "normalized_dup_cross_skeleton"}

    def test_same_skeleton_exempt_from_similarity(self, space: nd.FrozenVectorSpace) -> None:
        gate = nd.NearDupGate(space)
        gate.register(_row("a", "您好，我想查询公积金账户余额，谢谢。", skeleton="sk_x"))
        verdict = gate.check(_row("b", "同志，我想查询公积金账户余额，多谢。", skeleton="sk_x"))
        assert verdict.ok


class TestCalibration:
    def test_known_template_group_caught(self, tmp_path: Path) -> None:
        pilot = tmp_path / "tasks.jsonl"
        rows = [
            {
                "task_id": "t1",
                "cell": "account_balance_query×Finish",
                "difficulty_level": "L2",
                "family_id": "fam_1",
                "task": {"opening_message": "您好，我想查一下我的公积金账户情况，麻烦您帮我看看。"},
            },
            {
                "task_id": "t2",
                "cell": "account_balance_query×Finish",
                "difficulty_level": "L2",
                "family_id": "fam_2",
                "task": {"opening_message": "同志，我想查一下我的公积金账户情况，麻烦您帮我看看。"},
            },
            {
                "task_id": "t3",
                "cell": "account_balance_query×Finish",
                "difficulty_level": "L2",
                "family_id": "fam_3",
                "task": {"opening_message": "您好，我父亲住院了，我想替他查一下公积金账户。"},
            },
        ]
        pilot.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8"
        )
        report = nd.calibrate(pilot_path=pilot)
        assert report["groups"][0]["max_similarity"] > nd.REJECT_SIMILARITY
        # the greeting-swap twins normalize identically -> max pair catches them

    def test_frozen_policy_values(self) -> None:
        assert nd.FROZEN_POLICY.reject_similarity == 0.90
        assert nd.FROZEN_POLICY.review_floor == 0.82
        assert nd.FROZEN_POLICY.cross_split_reject == 0.85
