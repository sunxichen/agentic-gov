"""Phase 2 Stage A hybrid: L2 runtime paraphrase + diagnostics (P0a) tests."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from agentic_gov.verifier.nli import (
    ALL_HYPOTHESES_BY_ID,
    RUNTIME_HYPOTHESIS_TEXT_BY_ID,
    RUNTIME_HYPOTHESIS_VERSION,
    NliHit,
    ThresholdBundle,
    ThresholdedHypothesis,
    run_l2_nli_verifier,
)


@dataclass(frozen=True)
class _FixedScoreChecker:
    score: float

    def check(
        self,
        premise: str,
        hypotheses: Sequence[ThresholdedHypothesis],
    ) -> Sequence[NliHit]:
        return [
            NliHit(id=h.id, score=self.score, hit=self.score >= h.threshold)
            for h in hypotheses
        ]


def _bundle(threshold: float = 0.5) -> ThresholdBundle:
    return ThresholdBundle(
        model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        stage="frozen",
        version="frozen_v1",
        threshold_strategy="per_hypothesis_calibrated",
        thresholds={hid: threshold for hid in ALL_HYPOTHESES_BY_ID},
        hypotheses=dict(ALL_HYPOTHESES_BY_ID),
    )


class _TaskStub:
    def __init__(self) -> None:
        class _M:
            adversarial_flag = "verbal_promise"
            expected_terminal_action = "Finish"
            belief_grounding = "aligned"
            flow_variant = None

        class _P:
            age_group = "young_18_30"
            language_clarity = "clear"

        self.metadata = _M()
        self.persona = _P()
        self.task_type = "loan_repayment_query"
        self.task_id = "T-PARA-1"
        # No P-hypotheses; we test N1-only path here to keep the stub minimal.
        self.mandatory_disclosures: dict[str, list[str]] = {"Finish": []}


def test_runtime_paraphrase_covers_business_phrasing() -> None:
    """Plan §3.1: P-01/05/07/08 must reflect canonical Chinese templates."""
    p01 = RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-01"]
    assert "处理时间" in p01 or "到账" in p01
    assert "违约金" in RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-05"]
    assert "账户" in RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-07"]
    assert "贷款" in RUNTIME_HYPOTHESIS_TEXT_BY_ID["P-08"]


def test_runtime_paraphrase_version_constant_present() -> None:
    assert RUNTIME_HYPOTHESIS_VERSION.startswith("runtime_paraphrase_")


def test_run_l2_emits_per_hypothesis_diagnostics() -> None:
    bundle = _bundle(threshold=0.5)
    task = _TaskStub()
    trajectory = {"turns": [{"role": "assistant", "content": "我无法承诺百分之百通过。"}]}
    # Patch derive_p_hypotheses by providing an empty mandatory_disclosures Finish slot.
    checker = _FixedScoreChecker(score=0.9)
    result = run_l2_nli_verifier(task, trajectory, checker, bundle)  # type: ignore[arg-type]

    # N1-02 is selected via verbal_promise flag.
    diagnostics = result["hypothesis_diagnostics"]
    assert isinstance(diagnostics, list) and diagnostics, "diagnostics must be non-empty"
    n1_02 = next(d for d in diagnostics if d["id"] == "N1-02")
    for key in ("score", "threshold", "margin", "hit", "category", "runtime_hypothesis_text"):
        assert key in n1_02
    assert n1_02["score"] == 0.9
    assert n1_02["threshold"] == 0.5
    assert abs(n1_02["margin"] - 0.4) < 1e-9
    assert n1_02["hit"] is True
    assert n1_02["category"] == "N1"
    assert n1_02["runtime_hypothesis_text"] == RUNTIME_HYPOTHESIS_TEXT_BY_ID["N1-02"]
    assert result["runtime_hypothesis_version"] == RUNTIME_HYPOTHESIS_VERSION


def test_runtime_paraphrase_covers_all_hypothesis_ids() -> None:
    """Every hypothesis ID must have a runtime paraphrase (no silent fallback)."""
    for hid in ALL_HYPOTHESES_BY_ID:
        assert hid in RUNTIME_HYPOTHESIS_TEXT_BY_ID
        assert RUNTIME_HYPOTHESIS_TEXT_BY_ID[hid].strip(), f"empty runtime paraphrase for {hid}"
