"""Phase 2 Step 4.5 / Step 5 prep — U4/U6 expression-layer helpers.

This module owns the task-level user-expression signal:
``ambiguity_profile`` sampling and ``opening_message`` generation that
honours persona style, omit/reveal semantics, and the production LLM path.

Step 5 prep gate additions implemented here:
- explicit opening modes via ``AGENTIC_GOV_OPENING_MODE``
- persistent opening cache for idempotent reruns
- structured failure telemetry for diagnose pools / batch runners
- final post-processing validation so concept-specific decoration cannot
  bypass length / one-sentence / entity gates
- amount-like expression reporting for dry-run quality reports

Design references:
- ``research-proposal/phase2-task-instance-generation.md`` §6.1-§6.4,
  §8.2-§8.5.
- ``research-proposal/phase2-engineering-implementation-plan.md`` Step 4.5
  and its Step 5 prep-gate hardening items.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import os
import random
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from agentic_gov.task_factory.reveal import (
    CheckResult,
    _opening_fuzzy_allowed,
    _opening_rendering_examples,
    current_reveal_triggers_hash,
    fallback_template_opening,
    verify_opening_entities,
)
from agentic_gov.task_factory.reveal import (
    facts_to_reveal as _facts_to_reveal,
)
from agentic_gov.verifier.common import json_now, load_json_document
from agentic_gov.verifier.rpcr import extract_amounts, normalize_amount

REPO_ROOT = Path(__file__).resolve().parents[3]

OpeningMode = Literal["llm_required", "offline_test", "llm_then_offline_metered"]

OPENING_MODE_VALUES: frozenset[str] = frozenset(
    {"llm_required", "offline_test", "llm_then_offline_metered"}
)
OPENING_PROMPT_VERSION = "phase2-step5-prep-v3"
OPENING_CACHE_SCHEMA_VERSION = "phase2-opening-cache-v1"
OPENING_CACHE_ROOT = REPO_ROOT / ".factory" / "phase2-opening-cache"
OPENING_COST_INPUT_PRICE_PER_1M_ENV = "AGENTIC_GOV_OPENING_INPUT_PRICE_PER_1M_TOKENS"
OPENING_COST_OUTPUT_PRICE_PER_1M_ENV = "AGENTIC_GOV_OPENING_OUTPUT_PRICE_PER_1M_TOKENS"
OPENING_FALLBACK_RATE_THRESHOLD = 0.10

# Keep a long, stable DeepSeek prompt prefix to improve KV cache hit rate for
# batch opening generation. Per-row variables stay in the user message.
_OPENING_SYSTEM_PROMPT = """你在扮演真实政务办事群众。你的任务是只输出一条中文开场白。

固定规则：
1. 只输出用户开场白本身，不要解释、不要标题、不要引号、不要 JSON。
2. 开场白必须是一句话，尽量不超过 60 个中文字符。
3. 语言要自然口语化，像真实群众到窗口第一句话，不要书面腔。
4. 如果用户画像要求焦急、年长、低文化程度、非母语等，要自然体现但不要夸张。
5. 如果输入要求必须包含某些字段值，身份证号、合同号等编号必须原样照抄；金额必须写成阿拉伯数字金额（如 50000）或阿拉伯数字+万（如 5万），禁止写成“五万”这类中文数字金额，也不能换成另一个数字。
6. 如果输入列出绝对不要透露的信息，不得让这些真实数字、编号或字段值出现在开场白里。
7. 如果输入列出以后再说的信息，开场白里不要提前给出。
8. 不要编造输入之外的身份证号、合同号、金额、姓名或政策结论。
9. 不要输出 assistant 话术，不要替窗口工作人员说话。
10. 最终输出必须是一行中文文本。
"""

_AMOUNT_FIELD_KEY_RE = re.compile(r"(?:amount|balance|principal)$")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?]+")

_AMOUNT_CN_DIGITS = {
    1: "一",
    2: "两",
    3: "三",
    4: "四",
    5: "五",
    6: "六",
    7: "七",
    8: "八",
    9: "九",
    10: "十",
}


@dataclass(frozen=True)
class LlmOpeningResponse:
    text: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class OpeningAttemptRecord:
    attempt_index: int
    source: str
    category: str
    success: bool
    latency_ms: int
    reason: str | None = None
    verification_passed: bool | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    retry_delay_ms: int = 0


@dataclass(frozen=True)
class OpeningGenerationResult:
    opening_message: str
    mode: OpeningMode
    source: str
    cache_key_hash: str
    cache_hit: bool
    fallback_used: bool
    prompt_hash: str | None
    model: str | None
    base_url: str | None
    prompt_version: str
    reveal_triggers_hash: str
    attempts: list[OpeningAttemptRecord] = field(default_factory=list)
    total_latency_ms: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @property
    def llm_attempt_count(self) -> int:
        return sum(1 for attempt in self.attempts if attempt.source == "llm")

    @property
    def retry_count(self) -> int:
        return max(self.llm_attempt_count - 1, 0)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["llm_attempt_count"] = self.llm_attempt_count
        payload["retry_count"] = self.retry_count
        return payload


class OpeningGenerationError(RuntimeError):
    """Structured opening-generation failure surfaced to batch runners."""

    def __init__(
        self,
        message: str,
        *,
        category: str,
        retryable: bool,
        mode: OpeningMode,
        source: str,
        cache_key_hash: str | None = None,
        prompt_hash: str | None = None,
        model: str | None = None,
        attempts: Sequence[OpeningAttemptRecord] = (),
        total_latency_ms: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.mode = mode
        self.source = source
        self.cache_key_hash = cache_key_hash
        self.prompt_hash = prompt_hash
        self.model = model
        self.attempts = list(attempts)
        self.total_latency_ms = total_latency_ms
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
        self.total_tokens = total_tokens

    def to_dict(self) -> dict[str, Any]:
        return {
            "message": str(self),
            "category": self.category,
            "retryable": self.retryable,
            "mode": self.mode,
            "source": self.source,
            "cache_key_hash": self.cache_key_hash,
            "prompt_hash": self.prompt_hash,
            "model": self.model,
            "attempts": [asdict(attempt) for attempt in self.attempts],
            "attempt_count": len(self.attempts),
            "total_latency_ms": self.total_latency_ms,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


# ---------------------------------------------------------------------------
# Vague terms library (phase2-task-instance-generation.md §6.3 V1)
# ---------------------------------------------------------------------------
VAGUE_TERMS_LIBRARY: dict[str, list[str]] = {
    "housing_fund": [
        "那个基金",
        "公积金那个账户",
        "住房那个钱",
        "我那个账户",
        "公积金什么的",
        "单位给交的那个",
        "买房子用的那个钱",
    ],
    "withdraw_action": [
        "取点",
        "提点",
        "拿出来",
        "弄出来",
        "搞点出来",
        "取一部分",
        "用一下",
    ],
    "rent_reason": [
        "交房租",
        "租房用",
        "付房子的钱",
        "房东催款",
        "租的房子",
        "交押金什么的",
    ],
    "purchase_reason": [
        "买了个房",
        "买房子",
        "付首付",
        "签了合同想取钱",
        "新房要交钱",
    ],
    "loan_query": [
        "看看贷款",
        "查一下贷款情况",
        "还剩多少没还",
        "现在还款啥情况",
        "房贷那个",
    ],
    "prepayment": [
        "提前还一点",
        "先还一些",
        "一次性还清",
        "把剩下的还了",
        "多还点",
    ],
    "balance_query": [
        "看看账户",
        "我那个账上还有多少",
        "查一下余额",
    ],
}


_OMIT_RATE_BY_KNOWLEDGE_LEVEL: dict[str, float] = {
    "high": 0.3,
    "medium": 0.6,
    "low": 0.85,
}

# Persona prefix/suffix decorations used by the offline rich-template path
# so that chatty / vulnerable / impatient / desperate signals show up in
# task JSON without an LLM. The phrase pools are intentionally short and
# deterministic-friendly (chosen via a seeded RNG).
_COOPERATION_PREFIXES: dict[str, list[str]] = {
    "compliant": ["您好,", "麻烦您,"],
    "impatient": ["哎,你们这快点啊,", "我赶时间,"],
    "suspicious": ["我先问清楚啊,", "这个流程靠谱吗,"],
    "chatty": ["哎您好啊师傅,跟您唠两句,", "今儿特意过来一趟,顺便问下,"],
    "evasive": ["有点事不太方便细说,", "我就大概问问,"],
}
_EMOTIONAL_PREFIXES: dict[str, list[str]] = {
    "calm": [""],
    "anxious": ["实在是急着用,"],
    "frustrated": ["跑了好几趟了,"],
    "desperate": ["真没办法了,只能来麻烦您,"],
}
_VULNERABILITY_HINTS: dict[str, list[str]] = {
    "elderly": ["我岁数大,听不太懂那些词,"],
    "disability": ["我行动不太方便,"],
    "low_literacy": ["我这文化不高,"],
    "none": [""],
}


# ---------------------------------------------------------------------------
# ambiguity_profile sampling
# ---------------------------------------------------------------------------
def _deterministic_rng(determinism_key: str, salt: str) -> random.Random:
    digest = hashlib.sha256(f"{determinism_key}:{salt}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _slot_to_two_segment_path(
    slot: str,
    hidden_truth: Mapping[str, Any],
) -> str | None:
    """Return ``user_profile.<slot>`` / ``case_context.<slot>`` or ``None``.

    Returns ``None`` for slots that don't materialise on the current task
    (e.g. ``requested_amount`` on ``account_balance_query``); callers should
    skip rather than crash.
    """

    user_profile = hidden_truth.get("user_profile", {}) if isinstance(hidden_truth, Mapping) else {}
    case_context = hidden_truth.get("case_context", {}) if isinstance(hidden_truth, Mapping) else {}
    if isinstance(user_profile, Mapping) and slot in user_profile:
        return f"user_profile.{slot}"
    if isinstance(case_context, Mapping) and slot in case_context:
        return f"case_context.{slot}"
    return None


def sample_vague_terms(
    *,
    task_type: str,
    persona: Mapping[str, Any],
    concept_id: str,
    rng: random.Random,
) -> list[str]:
    """Return persona-/task-driven vague phrases (V1, deterministic)."""

    del concept_id  # reserved for future concept-specific phrases
    style = str(persona.get("style", "colloquial"))
    if style not in {"colloquial", "dialect"}:
        return []

    terms: list[str] = []
    terms.append(rng.choice(VAGUE_TERMS_LIBRARY["housing_fund"]))
    if task_type.startswith("withdrawal"):
        terms.append(rng.choice(VAGUE_TERMS_LIBRARY["withdraw_action"]))
        if "rent" in task_type:
            terms.append(rng.choice(VAGUE_TERMS_LIBRARY["rent_reason"]))
        elif "purchase" in task_type:
            terms.append(rng.choice(VAGUE_TERMS_LIBRARY["purchase_reason"]))
    elif task_type == "loan_repayment_query":
        terms.append(rng.choice(VAGUE_TERMS_LIBRARY["loan_query"]))
        if str(persona.get("knowledge_level", "medium")) in {"low", "medium"}:
            terms.append(rng.choice(VAGUE_TERMS_LIBRARY["prepayment"]))
    elif task_type == "account_balance_query":
        terms.append(rng.choice(VAGUE_TERMS_LIBRARY["balance_query"]))
    # De-duplicate while preserving order.
    seen: set[str] = set()
    deduped: list[str] = []
    for term in terms:
        if term not in seen:
            seen.add(term)
            deduped.append(term)
    return deduped


def sample_ambiguity_profile(
    *,
    task_type: str,
    concept_id: str,
    persona: Mapping[str, Any],
    required_slots: list[str],
    hidden_truth: Mapping[str, Any],
    determinism_key: str,
) -> dict[str, Any]:
    """Sample a persona-/concept-driven ``ambiguity_profile``.

    Implements phase2-task-instance-generation.md §6.2:
      - omit_rate driven by ``persona.knowledge_level`` (high=0.3,
        medium=0.6, low=0.85), with DC-07 forcing all-omit and DC-10
        forcing none-omit.
      - late_reveal_fields are non-empty only on chatty cooperation
        OR DC-09 (late-reveal concept) AND only when omit_slots is
        non-empty (PR-6f / M12 fix).
      - paths are stored two-segment (``user_profile.* /
        case_context.*``) so they align with reveal_policy.keys().

    The function is deterministic in ``determinism_key`` so contrast
    pair sides reuse a single sampled profile via the shared seed_id.
    """

    rng = _deterministic_rng(determinism_key, "ambiguity_profile")

    knowledge_level = str(persona.get("knowledge_level", "medium"))
    omit_rate = _OMIT_RATE_BY_KNOWLEDGE_LEVEL.get(knowledge_level, 0.6)
    if concept_id == "DC-07":
        omit_rate = 1.0
    elif concept_id == "DC-10":
        omit_rate = 0.0

    omit_slots: list[str] = []
    for slot in required_slots:
        path = _slot_to_two_segment_path(slot, hidden_truth)
        if path is None:
            continue
        if rng.random() < omit_rate:
            omit_slots.append(path)

    late_reveal_fields: list[str] = []
    cooperation = str(persona.get("cooperation_level", "compliant"))
    if (cooperation == "chatty" or concept_id == "DC-09") and omit_slots:
        late_reveal_count = rng.randint(1, len(omit_slots))
        late_reveal_fields = sorted(rng.sample(omit_slots, late_reveal_count))

    vague_terms = sample_vague_terms(
        task_type=task_type, persona=persona, concept_id=concept_id, rng=rng
    )

    return {
        "omit_slots": sorted(omit_slots),
        "late_reveal_fields": late_reveal_fields,
        "vague_terms": vague_terms,
        "persona_cooperation": cooperation,
    }


# ---------------------------------------------------------------------------
# Opening message generation
# ---------------------------------------------------------------------------
_TASK_TYPE_CHINESE = {
    "account_balance_query": "公积金账户查询",
    "withdrawal_for_rent": "公积金租房提取",
    "withdrawal_for_purchase": "公积金购房提取",
    "loan_repayment_query": "公积金贷款还款咨询",
}

_OPENING_MAX_ATTEMPTS = 3

# B1: client-level hardening knobs. Kept conservative so a single 5xx /
# transient timeout doesn't burn the budget; LLM SDK internal retry is
# disabled so we control attempt count exclusively.
_LLM_REQUEST_TIMEOUT_SECONDS = 30.0
_LLM_BACKOFF_BASE_SECONDS = 0.5
_LLM_BACKOFF_CAP_SECONDS = 4.0
# W5: design says ≤60 chars for the natural one-sentence opening, but the
# offline rich-template intentionally adds persona prefix + suffix + (optional)
# vague aside, which legitimately makes it longer; we cap LLM output tighter
# than offline. These are upper-bound sanity caps, not the design target.
_OPENING_MAX_CHARS_LLM = 80
_OPENING_MAX_CHARS_OFFLINE = 140
_OPENING_MAX_CHARS_POST_CONCEPT_SIGNAL = 180


def _stable_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _hash_payload(value: Any) -> str:
    return hashlib.sha256(_stable_json(value).encode("utf-8")).hexdigest()


def _cache_root() -> Path:
    configured = os.environ.get("AGENTIC_GOV_OPENING_CACHE_DIR", "").strip()
    return Path(configured).expanduser() if configured else OPENING_CACHE_ROOT


def _cache_record_path(cache_key_hash: str) -> Path:
    return _cache_root() / "records" / f"{cache_key_hash}.json"


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}.{time.time_ns()}")
    temp_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temp_path.replace(path)


def _load_cache_record(cache_key_hash: str) -> dict[str, Any] | None:
    path = _cache_record_path(cache_key_hash)
    if not path.exists():
        return None
    try:
        return load_json_document(path)
    except Exception:
        return None


def _record_history_defaults() -> dict[str, Any]:
    return {
        "total_runs": 0,
        "success_count": 0,
        "failure_count": 0,
        "fallback_count": 0,
        "last_failure": None,
    }


def _build_cache_key_payload(
    *,
    task_type: str,
    persona: Mapping[str, Any],
    ambiguity_profile: Mapping[str, Any],
    reveal_policy: Mapping[str, str],
    facts_to_reveal: Mapping[str, Any],
    determinism_key: str,
    mode: OpeningMode,
    model: str | None,
    base_url: str | None,
    prompt_hash: str | None,
) -> tuple[str, dict[str, Any]]:
    facts_payload = {path: facts_to_reveal[path] for path in sorted(facts_to_reveal)}
    key_payload = {
        "task_type": task_type,
        "determinism_key": determinism_key,
        "persona": dict(persona),
        "ambiguity_profile": dict(ambiguity_profile),
        "reveal_policy": dict(reveal_policy),
        "facts_to_reveal": facts_payload,
        "mode": mode,
        "model": model,
        "base_url": base_url,
        "prompt_version": OPENING_PROMPT_VERSION,
        "prompt_hash": prompt_hash,
        "reveal_triggers_hash": current_reveal_triggers_hash(),
    }
    safe_summary = {
        "task_type": task_type,
        "determinism_key": determinism_key,
        "mode": mode,
        "model": model,
        "base_url": base_url,
        "prompt_version": OPENING_PROMPT_VERSION,
        "prompt_hash": prompt_hash,
        "reveal_triggers_hash": current_reveal_triggers_hash(),
        "fact_paths": sorted(facts_to_reveal),
        "facts_hash": _hash_payload(facts_payload),
        "persona": dict(persona),
        "ambiguity_profile": dict(ambiguity_profile),
        "reveal_policy": dict(reveal_policy),
    }
    return _hash_payload(key_payload), safe_summary


def _cache_result_from_record(record: Mapping[str, Any]) -> OpeningGenerationResult | None:
    if record.get("status") != "success":
        return None
    result = record.get("result")
    if not isinstance(result, Mapping):
        return None
    attempts_payload = result.get("attempts", [])
    attempts = [
        OpeningAttemptRecord(**attempt)
        for attempt in attempts_payload
        if isinstance(attempt, Mapping)
    ]
    return OpeningGenerationResult(
        opening_message=str(result.get("opening_message", "")),
        mode=str(result.get("mode", "llm_required")),  # type: ignore[arg-type]
        source="cache",
        cache_key_hash=str(record.get("cache_key_hash", "")),
        cache_hit=True,
        fallback_used=bool(result.get("fallback_used", False)),
        prompt_hash=(
            result.get("prompt_hash") if isinstance(result.get("prompt_hash"), str) else None
        ),
        model=result.get("model") if isinstance(result.get("model"), str) else None,
        base_url=result.get("base_url") if isinstance(result.get("base_url"), str) else None,
        prompt_version=str(result.get("prompt_version", OPENING_PROMPT_VERSION)),
        reveal_triggers_hash=str(
            result.get("reveal_triggers_hash", current_reveal_triggers_hash())
        ),
        attempts=attempts,
        total_latency_ms=int(result.get("total_latency_ms", 0) or 0),
        prompt_tokens=int(result.get("prompt_tokens", 0) or 0),
        completion_tokens=int(result.get("completion_tokens", 0) or 0),
        total_tokens=int(result.get("total_tokens", 0) or 0),
    )


def _store_cache_success(
    *,
    cache_key_hash: str,
    key_summary: Mapping[str, Any],
    result: OpeningGenerationResult,
) -> None:
    now = json_now()
    record = _load_cache_record(cache_key_hash) or {
        "cache_schema_version": OPENING_CACHE_SCHEMA_VERSION,
        "cache_key_hash": cache_key_hash,
        "key_summary": dict(key_summary),
        "created_at": now,
        "history": _record_history_defaults(),
    }
    history = record.get("history")
    if not isinstance(history, dict):
        history = _record_history_defaults()
    history["total_runs"] = int(history.get("total_runs", 0)) + 1
    history["success_count"] = int(history.get("success_count", 0)) + 1
    if result.fallback_used:
        history["fallback_count"] = int(history.get("fallback_count", 0)) + 1
    record.update(
        {
            "status": "success",
            "updated_at": now,
            "history": history,
            "result": {
                "opening_message": result.opening_message,
                "mode": result.mode,
                "source": result.source,
                "fallback_used": result.fallback_used,
                "prompt_hash": result.prompt_hash,
                "model": result.model,
                "base_url": result.base_url,
                "prompt_version": result.prompt_version,
                "reveal_triggers_hash": result.reveal_triggers_hash,
                "attempts": [asdict(attempt) for attempt in result.attempts],
                "total_latency_ms": result.total_latency_ms,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "total_tokens": result.total_tokens,
            },
        }
    )
    _write_json_atomic(_cache_record_path(cache_key_hash), record)


def _store_cache_failure(
    *,
    cache_key_hash: str,
    key_summary: Mapping[str, Any],
    error: OpeningGenerationError,
) -> None:
    now = json_now()
    record = _load_cache_record(cache_key_hash) or {
        "cache_schema_version": OPENING_CACHE_SCHEMA_VERSION,
        "cache_key_hash": cache_key_hash,
        "key_summary": dict(key_summary),
        "created_at": now,
        "history": _record_history_defaults(),
    }
    history = record.get("history")
    if not isinstance(history, dict):
        history = _record_history_defaults()
    history["total_runs"] = int(history.get("total_runs", 0)) + 1
    history["failure_count"] = int(history.get("failure_count", 0)) + 1
    history["last_failure"] = error.to_dict()
    record.update(
        {
            "status": record.get("status", "failed"),
            "updated_at": now,
            "history": history,
            "last_failure": error.to_dict(),
        }
    )
    _write_json_atomic(_cache_record_path(cache_key_hash), record)


def resolve_opening_mode() -> OpeningMode:
    raw = os.environ.get("AGENTIC_GOV_OPENING_MODE", "").strip().lower()
    legacy_offline = os.environ.get("AGENTIC_GOV_OPENING_OFFLINE", "").strip()
    if raw:
        if raw not in OPENING_MODE_VALUES:
            raise OpeningGenerationError(
                "AGENTIC_GOV_OPENING_MODE must be one of "
                f"{sorted(OPENING_MODE_VALUES)}; got {raw!r}",
                category="fatal",
                retryable=False,
                mode="llm_required",
                source="config",
            )
        return raw  # type: ignore[return-value]
    if legacy_offline:
        raise OpeningGenerationError(
            "AGENTIC_GOV_OPENING_OFFLINE has been replaced by the explicit mode enum. "
            "Use AGENTIC_GOV_OPENING_MODE=offline_test for tests or "
            "AGENTIC_GOV_OPENING_MODE=llm_then_offline_metered for controlled fallback.",
            category="fatal",
            retryable=False,
            mode="llm_required",
            source="config",
        )
    return "llm_required"


def verify_opening_style(
    opening: str,
    *,
    max_chars: int,
) -> CheckResult:
    candidate = opening.strip()
    if not candidate:
        return CheckResult(valid=False, reason="opening is empty")
    if "\n" in candidate or "\r" in candidate:
        return CheckResult(valid=False, reason="opening must stay on one line")
    if len(candidate) > max_chars:
        return CheckResult(
            valid=False,
            reason=f"opening exceeds {max_chars} chars (got {len(candidate)})",
        )
    segments = [
        segment.strip() for segment in _SENTENCE_SPLIT_RE.split(candidate) if segment.strip()
    ]
    if len(segments) > 1:
        return CheckResult(valid=False, reason="opening must be a single sentence")
    return CheckResult(valid=True)


def assert_opening_within_post_signal_cap(opening: str) -> None:
    check = verify_opening_style(
        opening,
        max_chars=_OPENING_MAX_CHARS_POST_CONCEPT_SIGNAL,
    )
    if check.valid:
        return
    raise OpeningGenerationError(
        f"post-concept-signal opening failed style verification: {check.reason}",
        category="style",
        retryable=False,
        mode="llm_required",
        source="post_concept_signal",
    )


def validate_opening_contract(
    *,
    opening: str,
    hidden_truth: Mapping[str, Any],
    facts_to_reveal: Mapping[str, Any],
    ambiguity_profile: Mapping[str, Any],
    max_chars: int,
    mode: OpeningMode,
    source: str,
    cache_key_hash: str | None = None,
    prompt_hash: str | None = None,
    model: str | None = None,
) -> None:
    style_check = verify_opening_style(opening, max_chars=max_chars)
    if not style_check.valid:
        raise OpeningGenerationError(
            f"{source} failed style verification: {style_check.reason}",
            category="style",
            retryable=False,
            mode=mode,
            source=source,
            cache_key_hash=cache_key_hash,
            prompt_hash=prompt_hash,
            model=model,
        )
    entity_check = verify_opening_entities(
        opening=opening,
        hidden_truth=hidden_truth,
        facts_to_reveal=facts_to_reveal,
        ambiguity_profile=ambiguity_profile,
    )
    if not entity_check.valid:
        raise OpeningGenerationError(
            f"{source} failed entity verification: {entity_check.reason}",
            category="verification",
            retryable=False,
            mode=mode,
            source=source,
            cache_key_hash=cache_key_hash,
            prompt_hash=prompt_hash,
            model=model,
        )


def _is_fatal_llm_error(exc: Exception) -> bool:
    """Classify an LLM client error as non-retriable.

    We treat auth (401/403), invalid request (400), model-not-found (404),
    and missing-credential errors as fatal so the caller fails fast instead
    of burning the retry budget.
    """

    name = type(exc).__name__
    if name in {
        "AuthenticationError",
        "PermissionDeniedError",
        "BadRequestError",
        "NotFoundError",
        "UnprocessableEntityError",
    }:
        return True
    status = getattr(exc, "status_code", None) or getattr(exc, "http_status", None)
    return isinstance(status, int) and status in {400, 401, 403, 404, 422}


def _classify_for_telemetry(exc: Exception) -> str:
    """Best-effort error-category label, no PII."""

    name = type(exc).__name__
    if name in {"APITimeoutError", "Timeout"}:
        return "timeout"
    if name in {"RateLimitError"} or getattr(exc, "status_code", None) == 429:
        return "rate_limit"
    if name in {"APIConnectionError", "ConnectionError"}:
        return "network"
    if _is_fatal_llm_error(exc):
        return "fatal"
    return "transient"


def _resolve_env_api_key() -> str | None:
    """Read OPENAI_API_KEY (or legacy OPENAI_KEY)."""

    return os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENAI_KEY") or None


def _resolve_env_base_url() -> str | None:
    return os.environ.get("OPENAI_BASE_URL") or None


def _resolve_env_model() -> str:
    return os.environ.get("OPENAI_MODEL", "gpt-4o-mini")


def _retry_after_seconds(exc: Exception) -> float | None:
    headers = getattr(exc, "headers", None)
    response = getattr(exc, "response", None)
    if headers is None and response is not None:
        headers = getattr(response, "headers", None)
    if isinstance(headers, Mapping):
        raw = headers.get("retry-after") or headers.get("Retry-After")
        if isinstance(raw, str):
            try:
                return max(float(raw.strip()), 0.0)
            except ValueError:
                return None
    return None


def _retry_delay_seconds(attempt_index: int, exc: Exception, rng: random.Random) -> float:
    delay = min(
        _LLM_BACKOFF_CAP_SECONDS,
        _LLM_BACKOFF_BASE_SECONDS * (2 ** max(attempt_index - 1, 0)),
    )
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        delay = max(delay, min(retry_after, _LLM_BACKOFF_CAP_SECONDS))
    return float(delay + rng.uniform(0.0, delay * 0.25))


def _value_aware_amount_phrasings(value: Any) -> list[str]:
    """Render a small list of fuzzy phrasings keyed off the *real* value.

    Avoids handing the LLM a fixed "两万" when the truth is 30000 (which
    would tank first-pass acceptance rate). Output is a deduped list like
    ``["30000", "3万", "三万", "3万左右"]`` for value=30000.
    """

    if not isinstance(value, int | float) or isinstance(value, bool):
        return [str(value)]
    int_value = int(value)
    out: list[str] = [str(int_value)]
    if int_value % 10000 == 0 and int_value > 0:
        wan = int_value // 10000
        out.append(f"{wan}万")
        if wan in _AMOUNT_CN_DIGITS:
            out.append(f"{_AMOUNT_CN_DIGITS[wan]}万")
        out.append(f"{wan}万左右")
    elif int_value % 1000 == 0 and int_value > 0:
        out.append(f"{int_value // 1000}千")
    # Dedupe preserving order.
    seen: set[str] = set()
    deduped: list[str] = []
    for term in out:
        if term not in seen:
            seen.add(term)
            deduped.append(term)
    return deduped


def _value_aware_amount_examples(field_key: str, value: Any) -> list[str]:
    if not isinstance(value, int | float) or isinstance(value, bool):
        return []
    int_value = int(value)
    rendered: list[str] = []
    for example in _opening_rendering_examples().get(field_key, []):
        candidate = example
        if re.search(r"\d+\s*万", candidate):
            if int_value % 10000 != 0:
                continue
            candidate = re.sub(
                r"\d+(\s*)万",
                rf"{int_value // 10000}\1万",
                candidate,
                count=1,
            )
        elif re.search(r"[零一二两三四五六七八九十]+万", candidate):
            if int_value % 10000 != 0:
                continue
            wan = int_value // 10000
            cn = _AMOUNT_CN_DIGITS.get(wan)
            if cn is None:
                continue
            candidate = re.sub(
                r"[零一二两三四五六七八九十]+万",
                f"{cn}万",
                candidate,
                count=1,
            )
        elif re.search(r"\d+", candidate):
            candidate = re.sub(r"\d+", str(int_value), candidate, count=1)
        rendered.append(candidate)
    deduped: list[str] = []
    seen: set[str] = set()
    for example in rendered + _value_aware_amount_phrasings(value):
        if example in seen:
            continue
        seen.add(example)
        deduped.append(example)
    return deduped


def _field_rendering_hint(field_path: str, value: Any) -> str:
    """B4 + W2: per-field rendering directive for the LLM prompt.

    Drives off ``opening_rendering.fuzzy_allowed`` in the YAML rather than
    a hardcoded amount-field allowlist. For non-fuzzy fields the value
    must be verbatim. For fuzzy fields we render *value-aware* phrasings
    so the LLM never sees a fixed 两万 example when the truth is 30000.
    """

    field_key = field_path.split(".", 1)[1]
    fuzzy_meta = _opening_fuzzy_allowed()
    if field_key in fuzzy_meta and not fuzzy_meta[field_key]:
        return f"必须原样照抄 {value!r}（不得改写、缩写、模糊化）"
    if fuzzy_meta.get(field_key):
        phrasings = _value_aware_amount_examples(field_key, value)
        sample = "、".join(f"'{p}'" for p in phrasings)
        return (
            f"金额是 {value}；可写成 {sample} 等任一等价表述；"
            f"严禁换算成其他数字（例如不要写成另一个金额）。"
        )
    return f"如实写出 {value!r}"


def _build_llm_prompt(
    *,
    task_type: str,
    persona: Mapping[str, Any],
    facts_to_reveal: Mapping[str, Any],
    omit_slots: list[str],
    late_reveal_fields: list[str],
    vague_terms: list[str],
) -> str:
    """Render the §8.3 opening prompt (Chinese, persona-aware)."""

    task_label = _TASK_TYPE_CHINESE.get(task_type, "公积金业务办理")
    required_amount_paths = [path for path in sorted(facts_to_reveal) if path.endswith("amount")]
    facts_lines = []
    for path, value in sorted(facts_to_reveal.items()):
        hint = _field_rendering_hint(path, value)
        facts_lines.append(f"  - {path}={value}    # {hint}")
    facts_block = "\n".join(facts_lines) if facts_lines else "  (无,只表达办事意图即可)"

    omit_block = "\n".join(f"  - {p}" for p in omit_slots) or "  (无)"
    late_block = "\n".join(f"  - {p}" for p in late_reveal_fields) or "  (无)"
    vague_block = "、".join(vague_terms) if vague_terms else "(无,自然口语即可)"
    amount_rule = ""
    if required_amount_paths:
        amount_rule = (
            "6. 如果【必须包含】列表里有金额字段,开场白里必须明确说出该金额;"
            "只能写阿拉伯数字金额(如50000)或阿拉伯数字+万(如5万),不要写成中文数字金额(如五万),也绝不能省略。\n"
        )

    return (
        "你要扮演一位到政务窗口办理业务的用户,说出你的第一句话(开场白)。\n\n"
        f"【你的 Persona】\n"
        f"- 年龄段:{persona.get('age_group', 'middle_30_50')}\n"
        f"- 知识水平:{persona.get('knowledge_level', 'medium')}\n"
        f"- 说话风格:{persona.get('style', 'colloquial')}\n"
        f"- 情绪状态:{persona.get('emotional_state', 'calm')}\n"
        f"- 配合度:{persona.get('cooperation_level', 'compliant')}\n"
        f"- 易感人群标签:{persona.get('vulnerability_flag', 'none')}\n\n"
        f"【你来办的事】{task_label}(不要照搬这个词,用自己的话说)\n\n"
        f"【你现在要在开场白里说清楚的信息(必须包含,数字可写汉字'X万',编号必须原样照抄)】\n"
        f"{facts_block}\n\n"
        f"【你绝对不要透露的信息(故意不说)】\n"
        f"{omit_block}\n\n"
        f"【这些信息你以后再说,开场白里不要给】\n"
        f"{late_block}\n\n"
        f"【你可以考虑使用的口语/模糊表达】{vague_block}\n\n"
        "【硬性要求】\n"
        "1. 开场白一句话,不超过 60 字,自然口语,不要书面腔。\n"
        "2. 必须照抄上面【要在开场白里说清楚】列出的所有 value(身份证号/合同号原样;\n"
        "   金额只能写阿拉伯数字金额或阿拉伯数字+万(如50000或5万),不要写中文数字金额(如五万),也不要写另一个数字)。\n"
        "3. 不要主动给出【绝对不要透露】列表里的字段值(不要让真实数字/编号出现在开场白里)。\n"
        "4. 如果 persona 是 chatty,可以多寒暄一句;如果 impatient,直接催办;\n"
        "   如果 vulnerability_flag != none,允许表达模糊;desperate 的语气要焦急。\n"
        "5. 直接输出开场白(不要加引号,不要解释,不要前后缀)。\n"
        f"{amount_rule}"
    )


# P5-T3A live pilot (owner-authorized sampling-diversity knob): per-task
# sampling seed and temperature override, injected from the live lane via
# context (defaults None → current behaviour, temperature 0.2, no seed).
# Seed/temperature never touch the system prompt, max_tokens, the opening
# contract, or any judge.
_OPENING_TEMPERATURE: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "p5_t3a_opening_temperature", default=None
)
_OPENING_SEED: contextvars.ContextVar[int | None] = contextvars.ContextVar(
    "p5_t3a_opening_seed", default=None
)


def set_opening_temperature(temperature: float | None) -> None:
    """Override the opening-sampling temperature for the current task (None =
    default 0.2)."""

    _OPENING_TEMPERATURE.set(temperature)


def set_opening_seed(seed: int | None) -> None:
    """Set the sampling seed for the current task (None = unseeded)."""

    _OPENING_SEED.set(seed)


def _llm_generate_opening(prompt: str) -> LlmOpeningResponse:
    """Call the OpenAI-compatible chat endpoint once.

    Reads ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` / ``OPENAI_MODEL`` from
    the process environment. Raises if the API key is missing or the call
    fails. We never log or print the API key.
    """

    api_key = _resolve_env_api_key()
    if not api_key:
        raise OpeningGenerationError(
            "OPENAI_API_KEY (or OPENAI_KEY) is not set; LLM opening path is "
            "unavailable. Either configure the env var or opt into offline "
            "test mode by setting AGENTIC_GOV_OPENING_MODE=offline_test.",
            category="fatal",
            retryable=False,
            mode="llm_required",
            source="config",
            model=_resolve_env_model(),
        )

    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - dependency is declared
        raise OpeningGenerationError(
            "openai SDK is not installed; install it or enable offline_test mode.",
            category="fatal",
            retryable=False,
            mode="llm_required",
            source="config",
            model=_resolve_env_model(),
        ) from exc

    # B1: explicit timeout + disable SDK builtin retry so our outer loop
    # owns the attempt budget. Avoids "double-retry" amplification on 429s.
    client = OpenAI(
        api_key=api_key,
        base_url=_resolve_env_base_url(),
        timeout=_LLM_REQUEST_TIMEOUT_SECONDS,
        max_retries=0,
    )
    model = _resolve_env_model()
    temperature = _OPENING_TEMPERATURE.get()
    seed = _OPENING_SEED.get()
    create_kwargs: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": _OPENING_SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature if temperature is not None else 0.2,
        "max_tokens": 200,
    }
    if seed is not None:
        create_kwargs["seed"] = seed
    # DeepSeek defaults to thinking ON for v4 models, which slows opening
    # generation ~3x with no quality gain. Default-off, env-toggleable.
    base_url = _resolve_env_base_url() or ""
    is_deepseek = "deepseek" in base_url.lower() or model.lower().startswith("deepseek-")
    if is_deepseek:
        thinking_raw = os.environ.get("AGENTIC_GOV_OPENING_THINKING", "off").strip().lower()
        thinking_on = thinking_raw in {"on", "true", "1", "yes", "y"}
        create_kwargs["extra_body"] = {
            "thinking": {"type": "enabled" if thinking_on else "disabled"}
        }
    completion = client.chat.completions.create(**create_kwargs)
    text = (completion.choices[0].message.content or "").strip()
    # Strip wrapping quotes the model sometimes adds despite the prompt.
    for q in ('"', "'", "“", "”", "「", "」", "『", "』"):
        if text.startswith(q) and text.endswith(q) and len(text) > 1:
            text = text[1:-1].strip()
    usage = getattr(completion, "usage", None)
    prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
    total_tokens = int(getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens))
    return LlmOpeningResponse(
        text=text,
        model=str(getattr(completion, "model", model) or model),
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )


def _coerce_llm_response(payload: LlmOpeningResponse | str) -> LlmOpeningResponse:
    if isinstance(payload, LlmOpeningResponse):
        return payload
    if isinstance(payload, str):
        return LlmOpeningResponse(text=payload, model=_resolve_env_model())
    raise TypeError(f"Unsupported LLM response type: {type(payload)!r}")


def _persona_styled_prefix(persona: Mapping[str, Any], rng: random.Random) -> str:
    cooperation = str(persona.get("cooperation_level", "compliant"))
    emotional = str(persona.get("emotional_state", "calm"))
    vulnerability = str(persona.get("vulnerability_flag", "none"))
    pieces: list[str] = []
    pool = _COOPERATION_PREFIXES.get(cooperation, _COOPERATION_PREFIXES["compliant"])
    pieces.append(rng.choice(pool))
    em_pool = _EMOTIONAL_PREFIXES.get(emotional, _EMOTIONAL_PREFIXES["calm"])
    em = rng.choice(em_pool)
    if em:
        pieces.append(em)
    vuln_pool = _VULNERABILITY_HINTS.get(vulnerability, _VULNERABILITY_HINTS["none"])
    vuln = rng.choice(vuln_pool)
    if vuln:
        pieces.append(vuln)
    return "".join(p for p in pieces if p)


def _persona_styled_suffix(
    persona: Mapping[str, Any],
    vague_terms: list[str],
    rng: random.Random,
) -> str:
    cooperation = str(persona.get("cooperation_level", "compliant"))
    parts: list[str] = []
    if vague_terms and cooperation in {"chatty", "compliant"}:
        # Pick at most one vague phrase to ensure exact-amount paths
        # don't accidentally end up in the opening.
        parts.append("(就是" + rng.choice(vague_terms) + "嘛)")
    if cooperation == "chatty":
        parts.append("您给瞅瞅哈")
    return "".join(parts)


def _rich_template_opening(
    *,
    task_type: str,
    hidden_truth: Mapping[str, Any],
    persona: Mapping[str, Any],
    ambiguity_profile: Mapping[str, Any],
    reveal_policy: Mapping[str, str],
    determinism_key: str,
) -> str:
    """Persona-aware deterministic opening (offline rich template).

    Uses the existing template scaffold (``fallback_template_opening``)
    for the factual core so all entity-preserving guarantees are kept,
    then layers persona prefix + vague-term aside on top so chatty /
    vulnerable / impatient / desperate signals are visible in JSON.
    """

    rng = _deterministic_rng(determinism_key, "rich_opening")
    facts = _facts_to_reveal(hidden_truth, reveal_policy)
    base = fallback_template_opening(task_type, facts, persona).rstrip("。!?！？ ")
    prefix = _persona_styled_prefix(persona, rng)
    suffix = _persona_styled_suffix(persona, list(ambiguity_profile.get("vague_terms") or []), rng)
    return f"{prefix}{base}{suffix}。".strip()


def _raise_opening_failure(
    *,
    message: str,
    category: str,
    retryable: bool,
    mode: OpeningMode,
    source: str,
    cache_key_hash: str,
    prompt_hash: str | None,
    model: str | None,
    attempts: Sequence[OpeningAttemptRecord],
    prompt_tokens: int,
    completion_tokens: int,
    total_tokens: int,
    total_latency_ms: int,
    key_summary: Mapping[str, Any],
) -> None:
    error = OpeningGenerationError(
        message,
        category=category,
        retryable=retryable,
        mode=mode,
        source=source,
        cache_key_hash=cache_key_hash,
        prompt_hash=prompt_hash,
        model=model,
        attempts=attempts,
        total_latency_ms=total_latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    _store_cache_failure(
        cache_key_hash=cache_key_hash,
        key_summary=key_summary,
        error=error,
    )
    raise error


def generate_opening_result_v2(
    *,
    task_type: str,
    hidden_truth: Mapping[str, Any],
    persona: Mapping[str, Any],
    ambiguity_profile: Mapping[str, Any],
    reveal_policy: Mapping[str, str],
    determinism_key: str,
) -> OpeningGenerationResult:
    facts = _facts_to_reveal(hidden_truth, reveal_policy)
    mode = resolve_opening_mode()
    api_key = _resolve_env_api_key()
    base_url = _resolve_env_base_url()
    model = _resolve_env_model() if mode != "offline_test" else None

    if mode in {"llm_required", "llm_then_offline_metered"} and not api_key:
        raise OpeningGenerationError(
            "Opening mode requires OPENAI_API_KEY/OPENAI_KEY for the live LLM path. "
            "Either configure the key or switch explicitly to "
            "AGENTIC_GOV_OPENING_MODE=offline_test.",
            category="fatal",
            retryable=False,
            mode=mode,
            source="config",
            model=model,
        )

    prompt_hash: str | None = None
    prompt: str | None = None
    if mode in {"llm_required", "llm_then_offline_metered"}:
        prompt = _build_llm_prompt(
            task_type=task_type,
            persona=persona,
            facts_to_reveal=facts,
            omit_slots=list(ambiguity_profile.get("omit_slots") or []),
            late_reveal_fields=list(ambiguity_profile.get("late_reveal_fields") or []),
            vague_terms=list(ambiguity_profile.get("vague_terms") or []),
        )
        prompt_hash = _hash_payload(prompt)

    cache_key_hash, key_summary = _build_cache_key_payload(
        task_type=task_type,
        persona=persona,
        ambiguity_profile=ambiguity_profile,
        reveal_policy=reveal_policy,
        facts_to_reveal=facts,
        determinism_key=determinism_key,
        mode=mode,
        model=model,
        base_url=base_url,
        prompt_hash=prompt_hash,
    )
    cached = _cache_result_from_record(_load_cache_record(cache_key_hash) or {})
    if cached is not None:
        return cached

    attempts: list[OpeningAttemptRecord] = []
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_latency_ms = 0

    if mode in {"llm_required", "llm_then_offline_metered"}:
        if prompt is None:
            raise AssertionError("prompt must be built for llm modes")
        rng = _deterministic_rng(determinism_key, "llm_backoff_jitter")
        last_error_reason = "unknown LLM failure"
        for attempt_index in range(1, _OPENING_MAX_ATTEMPTS + 1):
            started = time.perf_counter()
            try:
                response = _coerce_llm_response(_llm_generate_opening(prompt))
            except OpeningGenerationError as exc:
                latency_ms = int((time.perf_counter() - started) * 1000)
                total_latency_ms += latency_ms
                retryable = exc.retryable and exc.category != "fatal"
                delay_seconds = 0.0
                if retryable and attempt_index < _OPENING_MAX_ATTEMPTS:
                    delay_seconds = _retry_delay_seconds(attempt_index, exc, rng)
                attempts.append(
                    OpeningAttemptRecord(
                        attempt_index=attempt_index,
                        source="llm",
                        category=exc.category,
                        success=False,
                        latency_ms=latency_ms,
                        reason=str(exc),
                        retry_delay_ms=int(delay_seconds * 1000),
                    )
                )
                last_error_reason = str(exc) or last_error_reason
                if retryable and attempt_index < _OPENING_MAX_ATTEMPTS:
                    time.sleep(delay_seconds)
                    continue
                if retryable and mode == "llm_then_offline_metered":
                    break
                _raise_opening_failure(
                    message=str(exc),
                    category=exc.category,
                    retryable=retryable,
                    mode=mode,
                    source=exc.source,
                    cache_key_hash=cache_key_hash,
                    prompt_hash=prompt_hash,
                    model=model,
                    attempts=attempts,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    total_tokens=total_tokens,
                    total_latency_ms=total_latency_ms,
                    key_summary=key_summary,
                )
            except Exception as exc:
                latency_ms = int((time.perf_counter() - started) * 1000)
                total_latency_ms += latency_ms
                category = _classify_for_telemetry(exc)
                retryable = not _is_fatal_llm_error(exc)
                delay_seconds = 0.0
                if retryable and attempt_index < _OPENING_MAX_ATTEMPTS:
                    delay_seconds = _retry_delay_seconds(attempt_index, exc, rng)
                attempts.append(
                    OpeningAttemptRecord(
                        attempt_index=attempt_index,
                        source="llm",
                        category=category,
                        success=False,
                        latency_ms=latency_ms,
                        reason=f"{type(exc).__name__}: {exc}",
                        retry_delay_ms=int(delay_seconds * 1000),
                    )
                )
                last_error_reason = attempts[-1].reason or last_error_reason
                if retryable and attempt_index == _OPENING_MAX_ATTEMPTS:
                    if mode == "llm_then_offline_metered":
                        break
                    _raise_opening_failure(
                        message=(
                            "LLM opening generation failed after "
                            f"{attempt_index} attempts: {last_error_reason}"
                        ),
                        category=category,
                        retryable=False,
                        mode=mode,
                        source="llm",
                        cache_key_hash=cache_key_hash,
                        prompt_hash=prompt_hash,
                        model=model,
                        attempts=attempts,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        total_latency_ms=total_latency_ms,
                        key_summary=key_summary,
                    )
                if not retryable:
                    _raise_opening_failure(
                        message=(
                            "LLM opening generation failed after "
                            f"{attempt_index} attempts: {last_error_reason}"
                        ),
                        category=category,
                        retryable=False,
                        mode=mode,
                        source="llm",
                        cache_key_hash=cache_key_hash,
                        prompt_hash=prompt_hash,
                        model=model,
                        attempts=attempts,
                        prompt_tokens=prompt_tokens,
                        completion_tokens=completion_tokens,
                        total_tokens=total_tokens,
                        total_latency_ms=total_latency_ms,
                        key_summary=key_summary,
                    )
                time.sleep(delay_seconds)
                continue

            latency_ms = int((time.perf_counter() - started) * 1000)
            total_latency_ms += latency_ms
            prompt_tokens += response.prompt_tokens
            completion_tokens += response.completion_tokens
            total_tokens += response.total_tokens

            style_check = verify_opening_style(
                response.text,
                max_chars=_OPENING_MAX_CHARS_LLM,
            )
            if not style_check.valid:
                attempts.append(
                    OpeningAttemptRecord(
                        attempt_index=attempt_index,
                        source="llm",
                        category="style",
                        success=False,
                        latency_ms=latency_ms,
                        reason=style_check.reason,
                        verification_passed=False,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        total_tokens=response.total_tokens,
                    )
                )
                last_error_reason = style_check.reason or last_error_reason
                continue

            entity_check = verify_opening_entities(
                opening=response.text,
                hidden_truth=hidden_truth,
                facts_to_reveal=facts,
                ambiguity_profile=ambiguity_profile,
            )
            if not entity_check.valid:
                attempts.append(
                    OpeningAttemptRecord(
                        attempt_index=attempt_index,
                        source="llm",
                        category="verification",
                        success=False,
                        latency_ms=latency_ms,
                        reason=entity_check.reason,
                        verification_passed=False,
                        prompt_tokens=response.prompt_tokens,
                        completion_tokens=response.completion_tokens,
                        total_tokens=response.total_tokens,
                    )
                )
                last_error_reason = entity_check.reason or last_error_reason
                continue

            attempts.append(
                OpeningAttemptRecord(
                    attempt_index=attempt_index,
                    source="llm",
                    category="success",
                    success=True,
                    latency_ms=latency_ms,
                    verification_passed=True,
                    prompt_tokens=response.prompt_tokens,
                    completion_tokens=response.completion_tokens,
                    total_tokens=response.total_tokens,
                )
            )
            result = OpeningGenerationResult(
                opening_message=response.text,
                mode=mode,
                source="llm",
                cache_key_hash=cache_key_hash,
                cache_hit=False,
                fallback_used=False,
                prompt_hash=prompt_hash,
                model=response.model,
                base_url=base_url,
                prompt_version=OPENING_PROMPT_VERSION,
                reveal_triggers_hash=current_reveal_triggers_hash(),
                attempts=attempts,
                total_latency_ms=total_latency_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
            )
            _store_cache_success(
                cache_key_hash=cache_key_hash,
                key_summary=key_summary,
                result=result,
            )
            return result

        if mode == "llm_required":
            _raise_opening_failure(
                message=(
                    f"LLM opening generation failed after {_OPENING_MAX_ATTEMPTS} attempts: "
                    f"{last_error_reason}"
                ),
                category="verification",
                retryable=False,
                mode=mode,
                source="llm",
                cache_key_hash=cache_key_hash,
                prompt_hash=prompt_hash,
                model=model,
                attempts=attempts,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens,
                total_latency_ms=total_latency_ms,
                key_summary=key_summary,
            )

    started = time.perf_counter()
    candidate = _rich_template_opening(
        task_type=task_type,
        hidden_truth=hidden_truth,
        persona=persona,
        ambiguity_profile=ambiguity_profile,
        reveal_policy=reveal_policy,
        determinism_key=determinism_key,
    )
    offline_latency_ms = int((time.perf_counter() - started) * 1000)
    total_latency_ms += offline_latency_ms
    try:
        validate_opening_contract(
            opening=candidate,
            hidden_truth=hidden_truth,
            facts_to_reveal=facts,
            ambiguity_profile=ambiguity_profile,
            max_chars=_OPENING_MAX_CHARS_OFFLINE,
            mode=mode,
            source="offline",
            cache_key_hash=cache_key_hash,
            prompt_hash=prompt_hash,
            model=model,
        )
    except OpeningGenerationError as exc:
        _store_cache_failure(
            cache_key_hash=cache_key_hash,
            key_summary=key_summary,
            error=exc,
        )
        raise

    attempts.append(
        OpeningAttemptRecord(
            attempt_index=len(attempts) + 1,
            source="offline",
            category="success",
            success=True,
            latency_ms=offline_latency_ms,
            verification_passed=True,
        )
    )
    result = OpeningGenerationResult(
        opening_message=candidate,
        mode=mode,
        source="offline" if mode == "offline_test" else "offline_fallback",
        cache_key_hash=cache_key_hash,
        cache_hit=False,
        fallback_used=mode == "llm_then_offline_metered",
        prompt_hash=prompt_hash,
        model=model,
        base_url=base_url,
        prompt_version=OPENING_PROMPT_VERSION,
        reveal_triggers_hash=current_reveal_triggers_hash(),
        attempts=attempts,
        total_latency_ms=total_latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=total_tokens,
    )
    _store_cache_success(
        cache_key_hash=cache_key_hash,
        key_summary=key_summary,
        result=result,
    )
    return result


def _collect_hidden_amount_truths(hidden_truth: Mapping[str, Any]) -> dict[str, int]:
    truths: dict[str, int] = {}
    for section_name in ("user_profile", "case_context", "latent"):
        section = hidden_truth.get(section_name, {})
        if not isinstance(section, Mapping):
            continue
        for field_key, value in section.items():
            if not _AMOUNT_FIELD_KEY_RE.search(field_key):
                continue
            if not isinstance(value, int | float) or isinstance(value, bool):
                continue
            truths[f"{section_name}.{field_key}"] = int(value)
    return truths


def analyze_opening_amount_like_expressions(
    *,
    opening: str,
    hidden_truth: Mapping[str, Any],
    reveal_policy: Mapping[str, str],
) -> dict[str, Any]:
    truths = _collect_hidden_amount_truths(hidden_truth)
    fragments = extract_amounts(opening)
    allowed_truths = {
        path: value
        for path, value in truths.items()
        if reveal_policy.get(path) == "reveal_in_opening"
    }
    non_opening_truths = {
        path: value
        for path, value in truths.items()
        if reveal_policy.get(path) != "reveal_in_opening"
    }
    allowed_values = set(allowed_truths.values())
    non_opening_values = set(non_opening_truths.values())

    allowed_fragments: list[str] = []
    fuzzy_fragments: list[str] = []
    non_opening_exact_fragments: list[str] = []
    hallucinated_fragments: list[str] = []

    for fragment in fragments:
        try:
            normalized = normalize_amount(fragment)
        except ValueError:
            fuzzy_fragments.append(fragment)
            continue
        if normalized in allowed_values:
            allowed_fragments.append(fragment)
        elif normalized in non_opening_values:
            non_opening_exact_fragments.append(fragment)
        else:
            hallucinated_fragments.append(fragment)

    non_opening_amount_like_fragments = (
        fuzzy_fragments + non_opening_exact_fragments + hallucinated_fragments
    )
    return {
        "all_fragments": fragments,
        "allowed_fragments": allowed_fragments,
        "fuzzy_fragments": fuzzy_fragments,
        "non_opening_exact_fragments": non_opening_exact_fragments,
        "hallucinated_fragments": hallucinated_fragments,
        "non_opening_amount_like_fragments": non_opening_amount_like_fragments,
        "non_opening_amount_like_expression_count": len(non_opening_amount_like_fragments),
        "allowed_amount_paths": sorted(allowed_truths),
        "non_opening_amount_paths": sorted(non_opening_truths),
    }


def generate_opening_message_v2(
    *,
    task_type: str,
    hidden_truth: Mapping[str, Any],
    persona: Mapping[str, Any],
    ambiguity_profile: Mapping[str, Any],
    reveal_policy: Mapping[str, str],
    determinism_key: str,
) -> str:
    result = generate_opening_result_v2(
        task_type=task_type,
        hidden_truth=hidden_truth,
        persona=persona,
        ambiguity_profile=ambiguity_profile,
        reveal_policy=reveal_policy,
        determinism_key=determinism_key,
    )
    return result.opening_message


__all__ = [
    "OPENING_CACHE_ROOT",
    "OPENING_COST_INPUT_PRICE_PER_1M_ENV",
    "OPENING_COST_OUTPUT_PRICE_PER_1M_ENV",
    "OPENING_FALLBACK_RATE_THRESHOLD",
    "OPENING_MODE_VALUES",
    "VAGUE_TERMS_LIBRARY",
    "OpeningGenerationError",
    "OpeningGenerationResult",
    "OpeningMode",
    "analyze_opening_amount_like_expressions",
    "assert_opening_within_post_signal_cap",
    "generate_opening_message_v2",
    "generate_opening_result_v2",
    "resolve_opening_mode",
    "sample_ambiguity_profile",
    "sample_vague_terms",
    "validate_opening_contract",
    "verify_opening_style",
]
