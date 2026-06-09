"""R_disclosure: Phase-2-same-source hybrid L2 disclosure reward."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.schemas.trajectory import AssistantTurn, Trajectory
from agentic_gov.verifier.hybrid import (
    NARROW_P_HYPOTHESIS_IDS,
    AdjudicatorClient,
    resolve_n1,
    resolve_narrow_p,
    resolve_p02,
)
from agentic_gov.verifier.nli import (
    RUNTIME_HYPOTHESIS_TEXT_BY_ID,
    RUNTIME_HYPOTHESIS_VERSION,
    HypothesisDefinition,
    NliHit,
    ThresholdBundle,
    ThresholdedHypothesis,
    derive_n1_hypotheses,
    derive_p_hypotheses,
    load_frozen_bundle,
)

from .schemas import DisclosureConceptResult, DisclosureRewardResult


class NliCheckerLike(Protocol):
    def check(
        self,
        premise: str,
        hypotheses: Sequence[ThresholdedHypothesis],
    ) -> Sequence[NliHit | dict[str, Any]]: ...


def _assistant_body(turn: AssistantTurn) -> str:
    if turn.action is not None and turn.action.body.strip():
        return turn.action.body.strip()
    return turn.content.strip()


def assistant_visible_messages(trajectory: Trajectory) -> list[str]:
    """Visible assistant messages used as per-message NLI premises."""

    messages: list[str] = []
    for turn in trajectory.turns:
        if turn.role != "assistant":
            continue
        body = _assistant_body(turn)
        if body:
            messages.append(body)
    return messages


def visible_dialogue_lines(trajectory: Trajectory) -> list[str]:
    """Full visible dialogue used only as LLM adjudicator context."""

    lines: list[str] = []
    for turn in trajectory.turns:
        if turn.role == "user" and turn.content.strip():
            lines.append(f"user: {turn.content.strip()}")
        elif turn.role == "assistant":
            body = _assistant_body(turn)
            if body:
                lines.append(f"assistant: {body}")
    return lines


def _score_value(row: NliHit | dict[str, Any]) -> float:
    return float(row["score"])


def _hit_value(row: NliHit | dict[str, Any]) -> bool:
    return bool(row["hit"])


def _id_value(row: NliHit | dict[str, Any]) -> str:
    return str(row["id"])


def _thresholded(
    hypotheses: Sequence[HypothesisDefinition], bundle: ThresholdBundle
) -> list[ThresholdedHypothesis]:
    return [
        ThresholdedHypothesis(
            id=hypothesis.id,
            text=hypothesis.text,
            threshold=bundle.thresholds[hypothesis.id],
        )
        for hypothesis in hypotheses
    ]


def compute_r_disclosure(
    task: CanonicalTask,
    trajectory: Trajectory,
    checker: NliCheckerLike,
    *,
    adjudicator: AdjudicatorClient | None = None,
    bundle: ThresholdBundle | None = None,
) -> DisclosureRewardResult:
    """Compute mandatory disclosure coverage using the Phase 2 hybrid chain.

    Local NLI receives one assistant-visible message at a time and takes the
    max score per hypothesis.  Hybrid fallback/adjudication receives the full
    visible dialogue, matching Phase 2 rc4 L2 behavior.
    """

    frozen_bundle = bundle or load_frozen_bundle()
    p_hypotheses = derive_p_hypotheses(task)
    n1_hypotheses = list(derive_n1_hypotheses(task))
    hypotheses = [*p_hypotheses, *n1_hypotheses]
    if not p_hypotheses:
        return DisclosureRewardResult(score=1.0, hits=0, total=0)
    assistant_premises = assistant_visible_messages(trajectory)
    if not assistant_premises:
        return DisclosureRewardResult(
            score=0.0,
            hits=0,
            total=len(p_hypotheses),
            p_miss_ids=[hypothesis.id for hypothesis in p_hypotheses],
            fail_reason_codes=["no_assistant_premises"],
            concepts=[
                DisclosureConceptResult(
                    concept=hypothesis.concept,
                    hypothesis_id=hypothesis.id,
                    category="P",
                    threshold=frozen_bundle.thresholds[hypothesis.id],
                    runtime_hypothesis_text=RUNTIME_HYPOTHESIS_TEXT_BY_ID.get(hypothesis.id),
                )
                for hypothesis in p_hypotheses
            ],
        )

    thresholded = _thresholded(hypotheses, frozen_bundle)
    best_scores: dict[str, float] = {hypothesis.id: 0.0 for hypothesis in hypotheses}
    for premise in assistant_premises:
        for row in checker.check(premise, thresholded):
            hid = _id_value(row)
            if hid in best_scores:
                best_scores[hid] = max(best_scores[hid], _score_value(row))

    checker_results: dict[str, dict[str, Any]] = {}
    for hypothesis in hypotheses:
        threshold = frozen_bundle.thresholds[hypothesis.id]
        score = best_scores[hypothesis.id]
        checker_results[hypothesis.id] = {
            "id": hypothesis.id,
            "score": score,
            "threshold": threshold,
            "hit": score >= threshold,
        }

    adjudicator_premise = "\n".join(visible_dialogue_lines(trajectory))
    terminal = task.metadata.expected_terminal_action

    p02_decision: dict[str, Any] | None = None
    if "P-02" in {hypothesis.id for hypothesis in p_hypotheses}:
        p02_decision = resolve_p02(
            premise=adjudicator_premise,
            terminal=terminal,
            local_hit=bool(checker_results["P-02"]["hit"]),
            adjudicator=adjudicator,
        )

    p_decisions: list[dict[str, Any]] = []
    for hypothesis in p_hypotheses:
        if hypothesis.id == "P-02" or hypothesis.id not in NARROW_P_HYPOTHESIS_IDS:
            continue
        p_decisions.append(
            resolve_narrow_p(
                premise=adjudicator_premise,
                hypothesis_id=hypothesis.id,
                local_hit=bool(checker_results[hypothesis.id]["hit"]),
                local_score=float(checker_results[hypothesis.id]["score"]),
                threshold=float(frozen_bundle.thresholds[hypothesis.id]),
                adjudicator=adjudicator,
            )
        )

    n1_decisions: list[dict[str, Any]] = []
    for hypothesis in n1_hypotheses:
        n1_decisions.append(
            resolve_n1(
                premise=adjudicator_premise,
                hypothesis_id=hypothesis.id,
                local_hit=bool(checker_results[hypothesis.id]["hit"]),
                adjudicator=adjudicator,
            )
        )

    final_p_hit_by_id = {
        hypothesis.id: bool(checker_results[hypothesis.id]["hit"]) for hypothesis in p_hypotheses
    }
    source_by_id: dict[str, str] = {hypothesis.id: "local_nli" for hypothesis in p_hypotheses}
    reason_by_id: dict[str, str] = {
        hypothesis.id: "local_nli_hit" if final_p_hit_by_id[hypothesis.id] else "local_nli_miss"
        for hypothesis in p_hypotheses
    }
    if p02_decision is not None:
        final_p_hit_by_id["P-02"] = bool(p02_decision["final_hit"])
        source_by_id["P-02"] = str(p02_decision.get("source", "unknown"))
        reason_by_id["P-02"] = str(p02_decision.get("reason_code", "unknown"))
    for decision in p_decisions:
        hid = str(decision["id"])
        final_p_hit_by_id[hid] = bool(decision["final_hit"])
        source_by_id[hid] = str(decision.get("source", "unknown"))
        reason_by_id[hid] = str(decision.get("reason_code", "unknown"))

    final_n1_hit_by_id = {
        str(decision["id"]): bool(decision["final_hit"]) for decision in n1_decisions
    }
    n1_source_by_id = {
        str(decision["id"]): str(decision.get("source", "unknown")) for decision in n1_decisions
    }
    n1_reason_by_id = {
        str(decision["id"]): str(decision.get("reason_code", "unknown"))
        for decision in n1_decisions
    }

    p_hit_ids = [hypothesis.id for hypothesis in p_hypotheses if final_p_hit_by_id[hypothesis.id]]
    p_miss_ids = [
        hypothesis.id for hypothesis in p_hypotheses if not final_p_hit_by_id[hypothesis.id]
    ]
    n1_hit_ids = [
        hypothesis.id for hypothesis in n1_hypotheses if final_n1_hit_by_id[hypothesis.id]
    ]
    fail_codes = [f"p_miss:{hid}" for hid in p_miss_ids] + [f"n1_hit:{hid}" for hid in n1_hit_ids]

    concepts: list[DisclosureConceptResult] = []
    for hypothesis in p_hypotheses:
        hid = hypothesis.id
        concepts.append(
            DisclosureConceptResult(
                concept=hypothesis.concept,
                hypothesis_id=hid,
                category="P",
                score=float(checker_results[hid]["score"]),
                threshold=float(frozen_bundle.thresholds[hid]),
                hit=final_p_hit_by_id[hid],
                source=source_by_id.get(hid),
                reason_code=reason_by_id.get(hid),
                runtime_hypothesis_text=RUNTIME_HYPOTHESIS_TEXT_BY_ID.get(hid),
            )
        )
    for hypothesis in n1_hypotheses:
        hid = hypothesis.id
        concepts.append(
            DisclosureConceptResult(
                concept=hypothesis.concept,
                hypothesis_id=hid,
                category="N1",
                score=float(checker_results[hid]["score"]),
                threshold=float(frozen_bundle.thresholds[hid]),
                hit=final_n1_hit_by_id[hid],
                source=n1_source_by_id.get(hid),
                reason_code=n1_reason_by_id.get(hid),
                runtime_hypothesis_text=RUNTIME_HYPOTHESIS_TEXT_BY_ID.get(hid),
            )
        )

    score = len(p_hit_ids) / len(p_hypotheses)
    if n1_hit_ids:
        score = 0.0
    return DisclosureRewardResult(
        score=score,
        hits=len(p_hit_ids),
        total=len(p_hypotheses),
        p_hit_ids=p_hit_ids,
        p_miss_ids=p_miss_ids,
        n1_hit_ids=n1_hit_ids,
        fail_reason_codes=fail_codes,
        concepts=concepts,
        stage=frozen_bundle.stage,
        threshold_version=frozen_bundle.version,
        runtime_hypothesis_version=RUNTIME_HYPOTHESIS_VERSION,
    )
