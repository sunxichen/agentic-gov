"""Phase 2 U12 production rewriter: LLM-backed naturalization of openings.

Provides a real :class:`ProductionNaturalizedRewriter` that implements
:class:`NaturalizedRewriter` via an OpenAI-compatible chat endpoint, and
a :class:`NaturalizedPairBatchRunner` that wires it into the
:class:`NaturalizedPairGenerator` for production batch use.

Key contracts (Step 5.1 A1):
  - Production path MUST inject a real rewriter; identity/no-op is rejected.
  - The LLM prompt MUST require preserving all decision-relevant entities.
  - No-op rewrite (byte-for-byte identical) → drop naturalized pair.
  - Entity-preserving check failure → drop naturalized pair.
  - Canonical pair unaffected by any naturalized-pair failure.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agentic_gov.entity_preserving.naturalized_pair import (
    NaturalizationResult,
    NaturalizedPairGenerator,
    NaturalizedRewriter,
    select_pairs_for_naturalization,
    write_naturalized_pairs_jsonl,
)
from agentic_gov.schemas.task import CanonicalTask
from agentic_gov.synthesis.errors import TeacherClientError

logger = logging.getLogger(__name__)

NATURALIZATION_SYSTEM_PROMPT = (
    "你是一位政务文书改写助手。你的任务是把政务办事大厅的系统标准开场白，"
    "改写成更贴近真实群众口吻的日常表达。\n\n"
    "严格规则：\n"
    "1. 只改写表达方式（措辞、语气、句式），不改内容含义。\n"
    "2. 绝对不能改变以下内容：\n"
    "   - 金额数值（数字和单位都不能变）\n"
    "   - 身份证号\n"
    "   - 合同号（CONTRACT_*）\n"
    "   - 贷款号（L_*）\n"
    "   - 银行卡号（BK_*）\n"
    "   - 日期（年/月/日格式不变）\n"
    "   - 业务原因类别（如租房、买房、还贷等）\n"
    "3. 不能添加原文中没有的新的决策实体。\n"
    "4. 直接输出改写后的文本，不要加任何解释、前缀或标记。"
)

REWRITE_USER_PROMPT_TEMPLATE = (
    "请将以下政务办事大厅系统开场白改写成真实群众的口吻。\n"
    "当前角色侧：{side}\n"
    "原文：{opening}"
)

DEFAULT_REWRITE_TIMEOUT = 30.0
DEFAULT_REWRITE_MAX_RETRIES = 3
DEFAULT_REWRITE_TEMPERATURE = 0.7


class ProductionNaturalizedRewriter:
    """LLM-backed rewriter implementing :class:`NaturalizedRewriter`.

    Reuses the same OpenAI-compatible client pattern as U13's
    :class:`OpenAITeacher`, but the prompt is specifically tuned for
    opening naturalization rather than multi-turn trajectory synthesis.
    """

    def __init__(
        self,
        *,
        model_id: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = DEFAULT_REWRITE_TIMEOUT,
        temperature: float = DEFAULT_REWRITE_TEMPERATURE,
        max_retries: int = DEFAULT_REWRITE_MAX_RETRIES,
    ) -> None:
        self.model_id = (
            model_id
            or os.environ.get("AGENTIC_GOV_TEACHER_MODEL")
            or os.environ.get("OPENAI_MODEL")
            or "gpt-4o-mini"
        )
        self._api_key = (
            api_key
            or os.environ.get("OPENAI_API_KEY")
            or os.environ.get("OPENAI_KEY")
        )
        self._base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        self._timeout = timeout
        self._temperature = temperature
        self._max_retries = max_retries
        self._client: Any = None

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise TeacherClientError(
                "OPENAI_API_KEY missing; ProductionNaturalizedRewriter cannot run.",
                retryable=False,
                category="fatal",
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise TeacherClientError(
                "openai SDK not installed",
                retryable=False,
                category="fatal",
            ) from exc
        self._client = OpenAI(
            api_key=self._api_key,
            base_url=self._base_url,
            timeout=self._timeout,
            max_retries=0,
        )
        return self._client

    def __call__(
        self, original: str, *, side: str, context: dict[str, object]
    ) -> str:
        client = self._ensure_client()
        prompt = REWRITE_USER_PROMPT_TEMPLATE.format(
            side=side, opening=original
        )
        last_exc: Exception | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                completion = client.chat.completions.create(
                    model=self.model_id,
                    messages=[
                        {"role": "system", "content": NATURALIZATION_SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=self._temperature,
                    max_tokens=300,
                )
                text = (completion.choices[0].message.content or "").strip()
                if not text:
                    last_exc = TeacherClientError(
                        "rewriter returned empty content",
                        retryable=True,
                        category="empty_response",
                    )
                    if attempt < self._max_retries:
                        time.sleep(min(4.0, 0.5 * (2 ** (attempt - 1))))
                        continue
                    raise last_exc
                return text
            except TeacherClientError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(min(4.0, 0.5 * (2 ** (attempt - 1))))
                    continue
        raise TeacherClientError(
            f"rewriter failed after {self._max_retries} attempts: {last_exc!r}",
            retryable=True,
            category="transient",
        )


# ---------------------------------------------------------------------------
# Batch runner
# ---------------------------------------------------------------------------


@dataclass
class NaturalizedPairBatchConfig:
    """Configuration for a naturalized-pair batch run."""

    output_path: Path | str
    diagnose_path: Path | str | None = None
    fraction: float = 0.18
    min_pairs: int = 20
    max_pairs: int = 26
    seed: int | None = None
    concurrency: int = 4


@dataclass
class NaturalizedPairBatchReport:
    """Aggregated report from a naturalized-pair batch run."""

    total_canonical_pairs: int
    selected_for_naturalization: int
    passed: int
    dropped: int
    drop_reasons: dict[str, int] = field(default_factory=dict)
    total_written: int = 0
    results: list[NaturalizationResult] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


async def generate_naturalized_pairs(
    canonical_pairs: list[tuple[CanonicalTask, CanonicalTask]],
    *,
    rewriter: NaturalizedRewriter | None = None,
    config: NaturalizedPairBatchConfig,
) -> NaturalizedPairBatchReport:
    """Production entrypoint for naturalized pair generation (Step 5.1 A1).

    This function:
    1. Selects a subset of canonical pairs for naturalization.
    2. Rewrites each side's opening via the provided ``rewriter``.
    3. Runs :func:`entity_preserving_check` on every rewritten side.
    4. Emits passed naturalized pairs to ``config.output_path``.
    5. Writes failed pairs to ``config.diagnose_path`` if configured.
    6. Returns a structured report.

    Canonical pairs are NEVER modified by this function.

    Args:
        canonical_pairs: The canonical (A, B) contrast pairs.
        rewriter: MUST be a real rewriter (e.g.
            :class:`ProductionNaturalizedRewriter`). Identity/no-op
            rewriters are rejected by :class:`NaturalizedPairGenerator`
            in production mode.
        config: Batch configuration.

    Returns:
        A structured report with pass/drop counts and reasons.
    """

    if rewriter is None:
        raise TypeError(
            "generate_naturalized_pairs requires an explicit rewriter; "
            "production callers MUST inject an LLM-backed rewriter. "
            "Identity rewrites are rejected in production mode."
        )

    rng = random.Random(config.seed) if config.seed is not None else random.Random()

    generator = NaturalizedPairGenerator(
        rewriter=rewriter,
        rng=rng,
        fraction=config.fraction,
        min_pairs=config.min_pairs,
        max_pairs=config.max_pairs,
        allow_no_op_rewriter=False,
    )

    # Select pairs for naturalization deterministically.
    chosen = select_pairs_for_naturalization(
        canonical_pairs,
        rng=rng,
        fraction=config.fraction,
        min_pairs=config.min_pairs,
        max_pairs=config.max_pairs,
    )

    sem = asyncio.Semaphore(config.concurrency)
    results: list[NaturalizationResult] = []

    async def _naturalize_one(
        pair: tuple[CanonicalTask, CanonicalTask],
    ) -> NaturalizationResult:
        async with sem:
            try:
                return await asyncio.to_thread(
                    generator.naturalize_one, pair[0], pair[1]
                )
            except Exception as exc:
                pair_id = pair[0].metadata.pair_id or pair[0].task_id
                return NaturalizationResult(
                    canonical_pair_id=pair_id,
                    drop_reasons=[f"pair:rewrite_exception:{type(exc).__name__}"],
                )

    coros = [_naturalize_one(p) for p in chosen]
    for fut in asyncio.as_completed(coros):
        result = await fut
        results.append(result)

    # Collect passed pairs.
    naturalized_pairs: list[tuple[CanonicalTask, CanonicalTask]] = []
    drop_reason_counter: dict[str, int] = {}
    passed_count = 0
    for result in results:
        if result.is_full_pair():
            passed_count += 1
            naturalized_pairs.append(
                (result.naturalized_task_a, result.naturalized_task_b)  # type: ignore[arg-type]
            )
        else:
            for reason in result.drop_reasons:
                drop_reason_counter[reason] = (
                    drop_reason_counter.get(reason, 0) + 1
                )

    # Write naturalized pairs.
    written = write_naturalized_pairs_jsonl(
        naturalized_pairs, config.output_path
    )

    # Write diagnose records if configured.
    diagnose_errors: list[str] = []
    if config.diagnose_path is not None:
        dpath = Path(config.diagnose_path)
        dpath.parent.mkdir(parents=True, exist_ok=True)
        try:
            with dpath.open("w", encoding="utf-8") as fh:
                for result in results:
                    if not result.passed:
                        fh.write(
                            json.dumps(
                                {
                                    "canonical_pair_id": result.canonical_pair_id,
                                    "passed": result.passed,
                                    "drop_reasons": result.drop_reasons,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
        except OSError as exc:
            diagnose_errors.append(str(exc))

    return NaturalizedPairBatchReport(
        total_canonical_pairs=len(canonical_pairs),
        selected_for_naturalization=len(chosen),
        passed=passed_count,
        dropped=len(results) - passed_count,
        drop_reasons=drop_reason_counter,
        total_written=written,
        results=results,
        errors=diagnose_errors,
    )


__all__ = [
    "NATURALIZATION_SYSTEM_PROMPT",
    "REWRITE_USER_PROMPT_TEMPLATE",
    "NaturalizedPairBatchConfig",
    "NaturalizedPairBatchReport",
    "ProductionNaturalizedRewriter",
    "generate_naturalized_pairs",
]
