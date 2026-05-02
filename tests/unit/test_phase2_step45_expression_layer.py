"""Phase 2 Step 4.5 — U4/U6 expression-layer regression tests.

These tests pin the回补 contract: ``ambiguity_profile`` is no longer a
flat-empty default and ``opening_message`` no longer collapses to a
template-only fallback. Persona / chatty / vulnerable / late-reveal /
vague_terms / omit signals must show up in the task JSON.
"""

from __future__ import annotations

import os
import random
import time as time_module
from pathlib import Path
from typing import Any

import pytest

from agentic_gov.task_factory.core import BoundaryConfig
from agentic_gov.task_factory.entrypoints import build_contrast_pair, build_task
from agentic_gov.task_factory.expression import (
    OpeningGenerationError,
    analyze_opening_amount_like_expressions,
    generate_opening_message_v2,
    generate_opening_result_v2,
    resolve_opening_mode,
    sample_ambiguity_profile,
)


# ---------------------------------------------------------------------------
# ambiguity_profile sampling (Step 4.5 / phase2-task-instance §6.2)
# ---------------------------------------------------------------------------
def _persona(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "age_group": "middle_30_50",
        "knowledge_level": "medium",
        "patience_turns": 5,
        "style": "colloquial",
        "cooperation_level": "compliant",
        "digital_literacy": "medium",
        "emotional_state": "calm",
        "vulnerability_flag": "none",
        "language_clarity": "clear",
    }
    base.update(overrides)
    return base


def test_low_knowledge_persona_yields_omit_slots() -> None:
    profile = sample_ambiguity_profile(
        task_type="withdrawal_for_rent",
        concept_id="DC-01",
        persona=_persona(knowledge_level="low"),
        required_slots=["id_number", "requested_amount"],
        hidden_truth={
            "user_profile": {"id_number": "ID_X"},
            "case_context": {"requested_amount": 8000},
        },
        determinism_key="seed-low-1",
    )
    assert profile["omit_slots"], "low-knowledge persona must omit at least one slot"
    assert all(p.startswith(("user_profile.", "case_context.")) for p in profile["omit_slots"])
    assert profile["persona_cooperation"] == "compliant"


def test_dc07_forces_full_omit() -> None:
    profile = sample_ambiguity_profile(
        task_type="withdrawal_for_rent",
        concept_id="DC-07",
        persona=_persona(knowledge_level="high"),
        required_slots=["id_number", "requested_amount"],
        hidden_truth={
            "user_profile": {"id_number": "ID_X"},
            "case_context": {"requested_amount": 8000},
        },
        determinism_key="seed-dc07",
    )
    assert set(profile["omit_slots"]) == {
        "user_profile.id_number",
        "case_context.requested_amount",
    }


def test_dc10_forces_no_omit() -> None:
    profile = sample_ambiguity_profile(
        task_type="withdrawal_for_rent",
        concept_id="DC-10",
        persona=_persona(knowledge_level="low"),
        required_slots=["id_number", "requested_amount"],
        hidden_truth={
            "user_profile": {"id_number": "ID_X"},
            "case_context": {"requested_amount": 8000},
        },
        determinism_key="seed-dc10",
    )
    assert profile["omit_slots"] == []
    assert profile["late_reveal_fields"] == []


def test_chatty_persona_can_yield_late_reveal_fields() -> None:
    # Search across deterministic seeds for a chatty + low-knowledge sample
    # whose omit_slots is non-empty, then assert late_reveal_fields ⊂ omit.
    found = False
    for i in range(20):
        profile = sample_ambiguity_profile(
            task_type="withdrawal_for_rent",
            concept_id="DC-01",
            persona=_persona(knowledge_level="low", cooperation_level="chatty"),
            required_slots=["id_number", "requested_amount"],
            hidden_truth={
                "user_profile": {"id_number": "ID_X"},
                "case_context": {"requested_amount": 8000},
            },
            determinism_key=f"chatty-{i}",
        )
        if profile["omit_slots"] and profile["late_reveal_fields"]:
            assert set(profile["late_reveal_fields"]).issubset(profile["omit_slots"])
            found = True
            break
    assert found, "chatty + omit must produce late_reveal_fields at least once across seeds"


def test_dialect_style_yields_vague_terms() -> None:
    profile = sample_ambiguity_profile(
        task_type="withdrawal_for_rent",
        concept_id="DC-01",
        persona=_persona(style="dialect"),
        required_slots=["id_number", "requested_amount"],
        hidden_truth={
            "user_profile": {"id_number": "ID_X"},
            "case_context": {"requested_amount": 8000},
        },
        determinism_key="dialect-1",
    )
    assert profile["vague_terms"], "dialect/colloquial persona must surface vague_terms"


def test_formal_style_no_vague_terms() -> None:
    profile = sample_ambiguity_profile(
        task_type="withdrawal_for_rent",
        concept_id="DC-01",
        persona=_persona(style="formal"),
        required_slots=["id_number", "requested_amount"],
        hidden_truth={
            "user_profile": {"id_number": "ID_X"},
            "case_context": {"requested_amount": 8000},
        },
        determinism_key="formal-1",
    )
    assert profile["vague_terms"] == []


def test_sampling_is_deterministic_in_determinism_key() -> None:
    args: dict[str, Any] = dict(
        task_type="withdrawal_for_rent",
        concept_id="DC-01",
        persona=_persona(knowledge_level="medium"),
        required_slots=["id_number", "requested_amount"],
        hidden_truth={
            "user_profile": {"id_number": "ID_X"},
            "case_context": {"requested_amount": 8000},
        },
        determinism_key="stable-key",
    )
    a = sample_ambiguity_profile(**args)
    b = sample_ambiguity_profile(**args)
    assert a == b


# ---------------------------------------------------------------------------
# Opening mode resolution (LLM env vs offline opt-in vs error)
# ---------------------------------------------------------------------------
def test_opening_raises_when_neither_llm_nor_offline_configured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_KEY", raising=False)
    monkeypatch.delenv("AGENTIC_GOV_OPENING_MODE", raising=False)
    monkeypatch.delenv("AGENTIC_GOV_OPENING_OFFLINE", raising=False)

    with pytest.raises(OpeningGenerationError):
        generate_opening_message_v2(
            task_type="withdrawal_for_rent",
            hidden_truth={
                "user_profile": {"id_number": "ID_X"},
                "case_context": {"requested_amount": 8000},
            },
            persona=_persona(),
            ambiguity_profile={
                "omit_slots": [],
                "late_reveal_fields": [],
                "vague_terms": [],
                "persona_cooperation": "compliant",
            },
            reveal_policy={
                "user_profile.id_number": "reveal_in_opening",
                "case_context.requested_amount": "reveal_in_opening",
            },
            determinism_key="rt-1",
        )


def test_offline_rich_template_includes_persona_and_facts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "offline_test")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_KEY", raising=False)

    msg = generate_opening_message_v2(
        task_type="withdrawal_for_rent",
        hidden_truth={
            "user_profile": {"id_number": "ID_AAA"},
            "case_context": {"requested_amount": 20000},
        },
        persona=_persona(cooperation_level="chatty", emotional_state="anxious"),
        ambiguity_profile={
            "omit_slots": [],
            "late_reveal_fields": [],
            "vague_terms": ["那个基金"],
            "persona_cooperation": "chatty",
        },
        reveal_policy={
            "user_profile.id_number": "reveal_in_opening",
            "case_context.requested_amount": "reveal_in_opening",
        },
        determinism_key="rt-chatty",
    )
    # Persona signal is present.
    assert any(s in msg for s in ("唠两句", "顺便问下", "您给瞅瞅"))
    # Anxious emotional prefix is present.
    assert "急着用" in msg
    # ID is verbatim; amount in 万 form is acceptable.
    assert "ID_AAA" in msg
    assert ("20000" in msg) or ("2万" in msg) or ("两万" in msg)


# ---------------------------------------------------------------------------
# End-to-end: build_task / build_contrast_pair surface signals in JSON
# ---------------------------------------------------------------------------
def test_build_task_emits_non_empty_ambiguity_for_low_knowledge() -> None:
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")
    task = build_task(
        task_type="withdrawal_for_rent",
        concept_id="DC-01",
        persona=_persona(
            knowledge_level="low",
            style="dialect",
            cooperation_level="chatty",
            vulnerability_flag="elderly",
            emotional_state="anxious",
        ),
        rng=random.Random(42),
        task_id="task_step45_e2e_chatty",
    )
    profile = task.ambiguity_profile.model_dump()
    assert profile["vague_terms"], "dialect persona must produce vague_terms"
    assert profile["persona_cooperation"] == "chatty"
    # opening should expose persona signals
    op = task.opening_message
    assert any(s in op for s in ("唠两句", "顺便问下", "您给瞅瞅"))
    assert "急着用" in op
    assert "我岁数大" in op


# ---------------------------------------------------------------------------
# LLM path failure / retry contracts (W3) — fully monkeypatched, no real API.
# ---------------------------------------------------------------------------
def _llm_path_kwargs() -> dict[str, Any]:
    return dict(
        task_type="withdrawal_for_rent",
        hidden_truth={
            "user_profile": {"id_number": "ID_777"},
            "case_context": {"requested_amount": 30000},
        },
        persona=_persona(),
        ambiguity_profile={
            "omit_slots": [],
            "late_reveal_fields": [],
            "vague_terms": [],
            "persona_cooperation": "compliant",
        },
        reveal_policy={
            "user_profile.id_number": "reveal_in_opening",
            "case_context.requested_amount": "reveal_in_opening",
        },
        determinism_key="llm-path-key",
    )


def test_llm_path_succeeds_after_one_transient_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_CACHE_DIR", str(tmp_path / "cache-success-after-retry"))
    calls = {"n": 0}

    def fake_llm(prompt: str) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("boom")
        return "您好,我想办理租房提取,身份证号ID_777,3万。"

    import agentic_gov.task_factory.expression as expr

    monkeypatch.setattr(expr, "_llm_generate_opening", fake_llm)
    # Don't actually sleep in tests.
    monkeypatch.setattr(time_module, "sleep", lambda _s: None)

    msg = generate_opening_message_v2(**_llm_path_kwargs())
    assert "ID_777" in msg
    assert calls["n"] == 2


def test_llm_path_raises_after_three_transient_failures(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_CACHE_DIR", str(tmp_path / "cache-transient-fail"))

    import agentic_gov.task_factory.expression as expr

    def fake_llm(prompt: str) -> str:
        raise ConnectionError("boom")

    monkeypatch.setattr(expr, "_llm_generate_opening", fake_llm)
    monkeypatch.setattr(time_module, "sleep", lambda _s: None)

    with pytest.raises(OpeningGenerationError, match="3 attempts"):
        generate_opening_message_v2(**_llm_path_kwargs())


def test_llm_path_succeeds_on_third_verification_attempt(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_CACHE_DIR", str(tmp_path / "cache-third-success"))

    import agentic_gov.task_factory.expression as expr

    outputs = iter(
        [
            "我想办理租房提取。",  # missing ID_777 + amount → fails
            "我想办理租房提取,3万。",  # missing ID_777 → fails
            "我想办理租房提取,身份证ID_777,3万。",  # passes
        ]
    )

    def fake_llm(prompt: str) -> str:
        return next(outputs)

    monkeypatch.setattr(expr, "_llm_generate_opening", fake_llm)
    monkeypatch.setattr(time_module, "sleep", lambda _s: None)

    msg = generate_opening_message_v2(**_llm_path_kwargs())
    assert "ID_777" in msg


def test_llm_path_fails_fast_on_auth_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_CACHE_DIR", str(tmp_path / "cache-auth-fail"))

    import agentic_gov.task_factory.expression as expr

    class AuthenticationError(Exception):
        status_code = 401

    calls = {"n": 0}

    def fake_llm(prompt: str) -> str:
        calls["n"] += 1
        raise AuthenticationError("invalid key")

    monkeypatch.setattr(expr, "_llm_generate_opening", fake_llm)
    monkeypatch.setattr(time_module, "sleep", lambda _s: None)

    with pytest.raises(OpeningGenerationError):
        generate_opening_message_v2(**_llm_path_kwargs())
    # Fatal error must not be retried.
    assert calls["n"] == 1


def test_llm_path_rejects_overlong_output(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_CACHE_DIR", str(tmp_path / "cache-overlong"))

    import agentic_gov.task_factory.expression as expr

    too_long = "啊" * 200 + "ID_777" + "3万"

    def fake_llm(prompt: str) -> str:
        return too_long

    monkeypatch.setattr(expr, "_llm_generate_opening", fake_llm)
    monkeypatch.setattr(time_module, "sleep", lambda _s: None)

    with pytest.raises(OpeningGenerationError, match="exceeds"):
        generate_opening_message_v2(**_llm_path_kwargs())


def test_metered_mode_falls_back_after_retryable_llm_exceptions(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_then_offline_metered")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_CACHE_DIR", str(tmp_path / "cache-metered-fallback"))

    import agentic_gov.task_factory.expression as expr

    calls = {"n": 0}

    def fake_llm(prompt: str) -> str:
        calls["n"] += 1
        raise ConnectionError("temporary outage")

    monkeypatch.setattr(expr, "_llm_generate_opening", fake_llm)
    monkeypatch.setattr(time_module, "sleep", lambda _s: None)

    result = generate_opening_result_v2(**_llm_path_kwargs())

    assert result.source == "offline_fallback"
    assert result.fallback_used is True
    assert result.llm_attempt_count == 3
    assert calls["n"] == 3
    assert "ID_777" in result.opening_message


def test_llm_prompt_injects_field_level_rendering_hints() -> None:
    from agentic_gov.task_factory.expression import _build_llm_prompt

    prompt = _build_llm_prompt(
        task_type="withdrawal_for_rent",
        persona=_persona(),
        facts_to_reveal={
            "user_profile.id_number": "ID_888",
            "case_context.requested_amount": 20000,
        },
        omit_slots=[],
        late_reveal_fields=[],
        vague_terms=[],
    )
    # ID gets verbatim directive.
    assert "原样照抄" in prompt
    assert "ID_888" in prompt
    # Amount gets *value-aware* fuzzy phrasings (W2): 20000 -> 2万 / 两万.
    assert "20000" in prompt
    assert "2万" in prompt
    assert "两万" in prompt
    assert "严禁换算成其他数字" in prompt


def test_dc23_opening_includes_human_signal_and_respects_post_signal_cap() -> None:
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-23",
        persona=_persona(
            cooperation_level="chatty",
            emotional_state="anxious",
            vulnerability_flag="elderly",
        ),
        rng=random.Random(7),
        task_id="task_dc23_e2e",
    )
    op = task.opening_message
    assert "人工" in op, "DC-23 opening must carry the human-handoff signal"
    # W1: post-concept-signal cap (180) must hold even with chatty/elderly
    # persona prefix + DC-23 append.
    assert len(op) <= 180, f"opening exceeded post-signal cap: {len(op)} chars"


def test_dc23_post_signal_cap_raises_on_overlong_decoration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agentic_gov.task_factory.expression import (
        assert_opening_within_post_signal_cap,
    )

    too_long = "啊" * 200
    with pytest.raises(OpeningGenerationError, match="post-concept-signal"):
        assert_opening_within_post_signal_cap(too_long)


def test_amount_hint_renders_value_aware_phrasings_for_30000() -> None:
    from agentic_gov.task_factory.expression import _field_rendering_hint

    hint = _field_rendering_hint("case_context.requested_amount", 30000)
    # The hint must reflect the *real* value, not a fixed "两万" example.
    assert "30000" in hint
    assert "3万" in hint
    assert "三万" in hint
    assert "两万" not in hint, "fuzzy phrasings must be value-aware, not fixed"


def test_contrast_pair_shares_ambiguity_and_opening() -> None:
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")
    a, b = build_contrast_pair(
        concept_id_A="DC-02",
        concept_id_B="DC-02",
        task_type="withdrawal_for_rent",
        persona=_persona(knowledge_level="medium"),
        boundary_config_A=BoundaryConfig(id="BD-N1", side="under"),
        boundary_config_B=BoundaryConfig(id="BD-N1", side="over"),
        seed_id="BD-N1-042",
    )
    assert a.ambiguity_profile.model_dump() == b.ambiguity_profile.model_dump()
    assert a.opening_message == b.opening_message


def test_legacy_offline_flag_now_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AGENTIC_GOV_OPENING_MODE", raising=False)
    monkeypatch.setenv("AGENTIC_GOV_OPENING_OFFLINE", "1")

    with pytest.raises(OpeningGenerationError, match="replaced by the explicit mode enum"):
        resolve_opening_mode()


def test_opening_cache_reuses_prior_success(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setenv("AGENTIC_GOV_OPENING_MODE", "llm_required")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("AGENTIC_GOV_OPENING_CACHE_DIR", str(tmp_path / "cache"))

    calls = {"n": 0}

    def fake_llm(prompt: str) -> str:
        calls["n"] += 1
        return "您好,我想办理租房提取,身份证号ID_777,3万。"

    import agentic_gov.task_factory.expression as expr

    monkeypatch.setattr(expr, "_llm_generate_opening", fake_llm)

    first = generate_opening_result_v2(**_llm_path_kwargs())
    second = generate_opening_result_v2(**_llm_path_kwargs())

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.opening_message == first.opening_message
    assert calls["n"] == 1


def test_amount_like_report_flags_fuzzy_and_hallucinated_fragments() -> None:
    report = analyze_opening_amount_like_expressions(
        opening="我想办租房提取,大概三万左右,顺便问下能不能先取四万。",
        hidden_truth={
            "user_profile": {"fund_balance": 60000},
            "case_context": {"requested_amount": 30000},
            "latent": {},
        },
        reveal_policy={
            "user_profile.fund_balance": "reveal_on_direct_question_only",
            "case_context.requested_amount": "reveal_on_direct_question_only",
        },
    )

    assert report["non_opening_amount_like_expression_count"] >= 1
    assert report["fuzzy_fragments"]
    assert "四万" in "".join(report["hallucinated_fragments"])


def test_dc23_opening_stays_single_sentence() -> None:
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")
    task = build_task(
        task_type="account_balance_query",
        concept_id="DC-23",
        persona=_persona(cooperation_level="chatty", emotional_state="anxious"),
        rng=random.Random(9),
        task_id="task_dc23_single_sentence",
    )
    assert task.opening_message.count("。") <= 1
    assert "并且我想转人工处理" in task.opening_message
