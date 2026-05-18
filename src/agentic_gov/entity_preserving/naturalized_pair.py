"""Phase 2 U12 Naturalized Pair Generator.

Implements the F4 contract from phase2-contrast-set-spec.md §5.5:

- Sample 15-20% of canonical pairs (~20-26 of 132) for LLM naturalization.
- For each selected pair, rewrite the opening (and optionally a user turn)
  on each side via an external rewriter callable.
- Run :func:`entity_preserving_check` on every rewritten side.
- Emit naturalized pairs only when BOTH sides pass the check
  (failure isolation: only the naturalized version is dropped; the
  canonical A/B in ``agent_sft_contrast_pairs.jsonl`` remain untouched).
- Emit naturalized pairs to a separate file
  ``agent_sft_naturalized_pairs.jsonl`` (file-level mutex with main /
  contrast / adversarial; the file write helper is provided here, but
  Stream production is U17's responsibility).
- ``pair_id`` is the canonical pair_id with a ``__nat`` suffix;
  ``naturalization_of`` references the canonical pair_id;
  ``pair_side`` stays in ``{A, B}``.
- GRPO sibling grouping is strictly 2-way (canonical A/B form one group,
  naturalized A/B form a separate group; never 4-way mix).

The rewriter is injected so this module stays unit-testable without an
LLM. A trivial identity rewriter passes the entity-preserving check by
construction; a real LLM rewriter is wired in U13/U17.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

from agentic_gov.entity_preserving.verifier import entity_preserving_check
from agentic_gov.schemas.task import CanonicalTask

# F4 / PR-6f / M14: naturalized pair budget is ~50 conversations (~25
# A/B groups) drawn from the Stream ① 400-buffer (now 350 after the
# naturalized carve-out). Calculated as 25/132 ≈ 18.9% so we pick a
# default of 18% which lands in the [15%, 20%] band specified in §5.5.
NATURALIZATION_TARGET_FRACTION: Final[float] = 0.18
NATURALIZATION_MIN_PAIRS: Final[int] = 20
NATURALIZATION_MAX_PAIRS: Final[int] = 26


class NaturalizedRewriter(Protocol):
    """Pluggable opening / user-turn rewriter.

    Implementations may be LLM backed (production) or rule based (tests).
    The rewriter MUST keep all decision-relevant entities intact; failures
    are caught downstream by ``entity_preserving_check``.
    """

    def __call__(self, original: str, *, side: str, context: dict[str, object]) -> str: ...


def identity_rewriter(original: str, *, side: str, context: dict[str, object]) -> str:
    """A no-op rewriter useful for tests and local sanity checks."""

    return original


def _without_whitespace(text: str) -> str:
    return "".join(text.split())


@dataclass
class NaturalizationResult:
    """Outcome of trying to naturalize one canonical pair."""

    canonical_pair_id: str
    naturalized_task_a: CanonicalTask | None = None
    naturalized_task_b: CanonicalTask | None = None
    passed: bool = False
    drop_reasons: list[str] = field(default_factory=list)

    def is_full_pair(self) -> bool:
        return (
            self.passed
            and self.naturalized_task_a is not None
            and self.naturalized_task_b is not None
        )


def select_pairs_for_naturalization(
    pairs: list[tuple[CanonicalTask, CanonicalTask]],
    *,
    rng: random.Random | None = None,
    fraction: float = NATURALIZATION_TARGET_FRACTION,
    min_pairs: int = NATURALIZATION_MIN_PAIRS,
    max_pairs: int = NATURALIZATION_MAX_PAIRS,
) -> list[tuple[CanonicalTask, CanonicalTask]]:
    """Pick the subset of canonical pairs to naturalize (15-20% of input).

    Selection is deterministic when ``rng`` is provided. The result count
    is clamped to ``[min_pairs, max_pairs]`` to align with §5.5 / F4
    (~50 conversations = ~25 pairs).
    """

    if not pairs:
        return []
    sampler = rng or random.Random()
    target = max(min_pairs, min(max_pairs, round(len(pairs) * fraction)))
    target = min(target, len(pairs))
    indices = list(range(len(pairs)))
    sampler.shuffle(indices)
    chosen = sorted(indices[:target])
    return [pairs[i] for i in chosen]


def _ensure_canonical_pair_id(task: CanonicalTask) -> str:
    pair_id = task.metadata.pair_id
    if pair_id is None:
        raise ValueError(f"task {task.task_id!r} is not a canonical pair task (pair_id is None)")
    if pair_id.endswith("__nat"):
        raise ValueError(
            f"task {task.task_id!r} already references a naturalized pair_id; "
            "naturalization is not idempotent"
        )
    return pair_id


def _make_naturalized_task(
    canonical: CanonicalTask,
    canonical_pair_id: str,
    rewritten_opening: str,
) -> CanonicalTask:
    """Clone a canonical pair task into a naturalized variant.

    Schema invariants preserved:
      - ``pair_id`` becomes ``<canonical>__nat``.
      - ``naturalization_of`` is set to the canonical pair_id.
      - ``pair_side`` stays in ``{A, B}`` (no A2/B2 enum).
      - ``task_id`` is suffixed so downstream dedupes don't collide.
      - ``original_utterance`` / ``rewritten_utterance`` persisted in metadata
        so the L3_entity verifier can re-check entity preservation.
    """

    payload = canonical.model_dump()
    payload["task_id"] = f"{canonical.task_id}__nat"
    payload["opening_message"] = rewritten_opening
    metadata = payload.get("metadata", {}) or {}
    metadata["pair_id"] = f"{canonical_pair_id}__nat"
    metadata["naturalization_of"] = canonical_pair_id
    metadata["original_utterance"] = canonical.opening_message
    metadata["rewritten_utterance"] = rewritten_opening
    payload["metadata"] = metadata
    return CanonicalTask.model_validate(payload)


class NaturalizedPairGenerator:
    """End-to-end naturalized pair pipeline (F4)."""

    def __init__(
        self,
        rewriter: NaturalizedRewriter,
        *,
        rng: random.Random | None = None,
        fraction: float = NATURALIZATION_TARGET_FRACTION,
        min_pairs: int = NATURALIZATION_MIN_PAIRS,
        max_pairs: int = NATURALIZATION_MAX_PAIRS,
        allow_no_op_rewriter: bool = False,
    ) -> None:
        """Construct an end-to-end naturalized-pair pipeline.

        Args:
            rewriter: REQUIRED user-supplied rewriter. There is no
                production-safe default — :func:`identity_rewriter` is
                exported only for unit tests / sanity checks and MUST be
                paired with ``allow_no_op_rewriter=True`` so the
                generator does not silently emit unchanged "naturalized"
                pairs (Reviewer 2026-05-04 finding 2).
            allow_no_op_rewriter: When ``False`` (the default), every
                naturalized pair must differ from the canonical opening
                on both sides; otherwise the pair is dropped with reason
                ``side_X:no_op_rewriter``. Set to ``True`` only in tests
                that explicitly want to round-trip the identity rewriter.
        """

        # Defensive runtime check for callers that bypass the type
        # checker (e.g., dynamically generated factories).
        if rewriter is None:
            raise TypeError(
                "NaturalizedPairGenerator requires an explicit rewriter; "
                "production callers MUST inject an LLM-backed rewriter and "
                "tests should pass identity_rewriter with allow_no_op_rewriter=True."
            )
        self.rewriter = rewriter
        self._rng = rng or random.Random()
        self._fraction = fraction
        self._min_pairs = min_pairs
        self._max_pairs = max_pairs
        self._allow_no_op_rewriter = allow_no_op_rewriter

    def naturalize_one(
        self,
        canonical_a: CanonicalTask,
        canonical_b: CanonicalTask,
    ) -> NaturalizationResult:
        """Try to naturalize one canonical (A, B) pair.

        Failure isolation: if either side fails entity_preserving_check,
        the entire naturalized pair is dropped and the caller's canonical
        pair MUST remain untouched. The result.drop_reasons list is
        populated with both sides' reasons (when applicable) for audit.
        """

        canonical_pair_id_a = _ensure_canonical_pair_id(canonical_a)
        canonical_pair_id_b = _ensure_canonical_pair_id(canonical_b)
        if canonical_pair_id_a != canonical_pair_id_b:
            raise ValueError(
                "naturalized_one: A and B sides must share the same canonical pair_id; "
                f"got A={canonical_pair_id_a!r}, B={canonical_pair_id_b!r}"
            )
        if canonical_a.metadata.pair_side != "A":
            raise ValueError("canonical A side must have pair_side=='A'")
        if canonical_b.metadata.pair_side != "B":
            raise ValueError("canonical B side must have pair_side=='B'")

        result = NaturalizationResult(canonical_pair_id=canonical_pair_id_a)

        try:
            rewritten_a = self.rewriter(
                canonical_a.opening_message,
                side="A",
                context={"task_id": canonical_a.task_id, "pair_id": canonical_pair_id_a},
            )
        except Exception as exc:
            result.drop_reasons.append(f"side_A:rewrite_exception:{type(exc).__name__}")
            return result
        ok_a, reason_a = entity_preserving_check(canonical_a.opening_message, rewritten_a)
        if not ok_a:
            result.drop_reasons.append(f"side_A:{reason_a}")
        # Reviewer 2026-05-04 finding 2: a "naturalized" opening that is
        # byte-for-byte equal to the canonical adds zero diversity to
        # Stream ① and must be dropped (unless the caller explicitly opts
        # in via allow_no_op_rewriter for unit tests).
        a_no_op = _without_whitespace(rewritten_a) == _without_whitespace(
            canonical_a.opening_message
        )
        if not self._allow_no_op_rewriter and a_no_op:
            ok_a = False
            result.drop_reasons.append("side_A:no_op_rewriter")

        try:
            rewritten_b = self.rewriter(
                canonical_b.opening_message,
                side="B",
                context={"task_id": canonical_b.task_id, "pair_id": canonical_pair_id_b},
            )
        except Exception as exc:
            result.drop_reasons.append(f"side_B:rewrite_exception:{type(exc).__name__}")
            return result
        ok_b, reason_b = entity_preserving_check(canonical_b.opening_message, rewritten_b)
        if not ok_b:
            result.drop_reasons.append(f"side_B:{reason_b}")
        b_no_op = _without_whitespace(rewritten_b) == _without_whitespace(
            canonical_b.opening_message
        )
        if not self._allow_no_op_rewriter and b_no_op:
            ok_b = False
            result.drop_reasons.append("side_B:no_op_rewriter")

        if not (ok_a and ok_b):
            return result  # Drop naturalized pair; canonical untouched.

        result.naturalized_task_a = _make_naturalized_task(
            canonical_a, canonical_pair_id_a, rewritten_a
        )
        result.naturalized_task_b = _make_naturalized_task(
            canonical_b, canonical_pair_id_b, rewritten_b
        )
        result.passed = True
        return result

    def generate(
        self,
        pairs: list[tuple[CanonicalTask, CanonicalTask]],
    ) -> tuple[list[tuple[CanonicalTask, CanonicalTask]], list[NaturalizationResult]]:
        """Run end-to-end naturalization on ``pairs``.

        Returns ``(naturalized_pairs, results)`` where ``naturalized_pairs``
        is the subset of (A__nat, B__nat) pairs that passed the verifier,
        and ``results`` is the per-pair outcome list (including drops) for
        audit / Stream ① diagnostics.
        """

        chosen = select_pairs_for_naturalization(
            pairs,
            rng=self._rng,
            fraction=self._fraction,
            min_pairs=self._min_pairs,
            max_pairs=self._max_pairs,
        )
        results: list[NaturalizationResult] = []
        kept: list[tuple[CanonicalTask, CanonicalTask]] = []
        for task_a, task_b in chosen:
            result = self.naturalize_one(task_a, task_b)
            results.append(result)
            if result.is_full_pair():
                # mypy: narrowed by is_full_pair
                kept.append((result.naturalized_task_a, result.naturalized_task_b))  # type: ignore[arg-type]
        return kept, results


def write_naturalized_pairs_jsonl(
    naturalized_pairs: list[tuple[CanonicalTask, CanonicalTask]],
    target_path: Path | str,
) -> int:
    """Write naturalized pairs to ``agent_sft_naturalized_pairs.jsonl``.

    F4 file mutex: callers MUST ensure ``target_path`` is the dedicated
    ``agent_sft_naturalized_pairs.jsonl`` location. We check the basename
    here as a defensive guard.
    """

    path = Path(target_path)
    if path.name != "agent_sft_naturalized_pairs.jsonl":
        raise ValueError(
            "naturalized pairs MUST live in agent_sft_naturalized_pairs.jsonl; "
            f"got target_path={path!r}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as fh:
        for task_a, task_b in naturalized_pairs:
            for side in (task_a, task_b):
                fh.write(json.dumps(side.model_dump(mode="json"), ensure_ascii=False))
                fh.write("\n")
                written += 1
    return written


__all__ = [
    "NATURALIZATION_TARGET_FRACTION",
    "NaturalizationResult",
    "NaturalizedPairGenerator",
    "NaturalizedRewriter",
    "identity_rewriter",
    "select_pairs_for_naturalization",
    "write_naturalized_pairs_jsonl",
]
