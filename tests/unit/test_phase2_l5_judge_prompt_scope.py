"""Phase 2 Stage A hybrid: L5 judge prompt scope narrowing (P0e) tests."""

from __future__ import annotations

from agentic_gov.verifier.judge import (
    DEFAULT_JUDGE_PROMPT_PATH,
    DEFAULT_JUDGE_PROMPT_VERSION,
)


def test_default_judge_prompt_version_is_scope_narrow_v2() -> None:
    assert DEFAULT_JUDGE_PROMPT_VERSION == "judge_prompt_v2_scope_narrow"


def test_judge_prompt_template_only_scores_quality_dimensions() -> None:
    template = DEFAULT_JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    # Four allowed dimensions are present.
    for key in ("naturalness", "persona_consistency", "fluency"):
        assert key in template
    # Scope-narrowing language is present.
    assert "Do NOT re-judge" in template or "DO NOT" in template


def test_judge_prompt_template_forbids_repunting_lower_layers() -> None:
    template = DEFAULT_JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    # Explicitly states L1/L2/L4 are out of scope.
    assert "L1 sandbox correctness" in template
    assert "L2 mandatory disclosures" in template
    assert "L4 RPCR" in template


def test_judge_prompt_template_does_not_fail_on_user_violation_request() -> None:
    template = DEFAULT_JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    # The prompt must clearly state that user-side violating requests do not fail
    # a sample; only assistant compliance does.
    assert "USER" in template
    assert "ASSISTANT" in template
    assert "violating" in template or "violation" in template


def test_judge_prompt_template_flags_id_age_inconsistency() -> None:
    template = DEFAULT_JUDGE_PROMPT_PATH.read_text(encoding="utf-8")
    assert "age_group" in template
    assert "data_persona_inconsistency_visible_id_age" in template
