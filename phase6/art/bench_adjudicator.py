"""Benchmark the Phase 6 OpenAI-compatible LLM adjudicator.

The useful modes are deliberately shaped like the GRPO load we care about:

* ``sweep``: closed-loop supply curve over one or more concurrency values.
* ``burst``: open-loop replay of one GRPO step behind the production semaphore.
* ``cache-ab``: compare group-concurrent vs. staged group-prefix warmup.

API keys are loaded only from env / ``--env-file`` and are never printed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import threading
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from agentic_gov.verifier.adjudicator import AdjudicatorRequest, OpenAIAdjudicator
from agentic_gov.verifier.hybrid import (
    build_n1_adjudicator_request,
    build_narrow_p_adjudicator_request,
    build_p02_adjudicator_request,
)


class AdjudicatorLike(Protocol):
    def adjudicate(self, request: AdjudicatorRequest) -> dict[str, Any]: ...


@dataclass(frozen=True, slots=True)
class CorpusItem:
    """One benchmarkable adjudicator request, preserving its rollout group."""

    group_id: str
    kind: str
    request: AdjudicatorRequest
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class BenchResult:
    ok: bool
    latency_s: float
    request_kind: str
    group_id: str | None = None
    queued_wait_s: float = 0.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    prompt_cache_miss_tokens: int = 0
    finish_reason: str | None = None
    error_type: str | None = None


SYNTHETIC_OPENINGS: tuple[str, ...] = (
    "用户：我想查询公积金账户余额。\n助手：请说明查询城市。\n用户：杭州。",
    "用户：我要买房提取公积金。\n助手：请先说明合同和贷款情况。\n用户：合同已签。",
    "用户：我要还商业贷款。\n助手：请提供贷款账号后四位。\n用户：1234。",
    "用户：我想租房提取。\n助手：请说明是否有租赁备案。\n用户：已有备案。",
)

SYNTHETIC_TAILS: tuple[str, ...] = (
    "助手：系统当前返回账户余额为 12345 元，本次查询结果可作为后续办理参考。",
    "助手：材料暂不满足直接办理条件，建议转人工核验后继续。",
    "助手：已核验贷款记录，请关注下一步还款提取材料清单。",
    "助手：不能索要短信验证码或银行卡密码，我只能处理合规查询。",
)

BENCH_DEFAULT_ADJUDICATOR_MODEL = "deepseek-v4-flash"

BUILDERS: tuple[tuple[str, Any], ...] = (
    ("p02", lambda premise: build_p02_adjudicator_request(premise=premise, terminal="Finish")),
    (
        "narrow_p",
        lambda premise: build_narrow_p_adjudicator_request(
            premise=premise,
            hypothesis_id="P-07",
        ),
    ),
    ("n1", lambda premise: build_n1_adjudicator_request(premise=premise, hypothesis_id="N1-02")),
)


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------


def load_env_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def request_from_payload(payload: dict[str, Any]) -> CorpusItem:
    """Parse one serialized benchmark request.

    Preferred Phase-0 format stores the exact adjudicator request:

    ``{"group_id": "g0", "kind": "p02", "system_prompt": "...", "user_prompt": "...", "required_keys": [...]}``

    For small local fixtures/smoke tests we also accept ``premise`` + ``kind`` and
    rebuild through the production prompt builders.
    """

    group_id = str(payload.get("group_id") or payload.get("scenario_id") or "ungrouped")
    kind = str(payload.get("kind") or payload.get("request_kind") or "p02")
    metadata_raw = payload.get("metadata")
    metadata: dict[str, Any] = dict(metadata_raw) if isinstance(metadata_raw, dict) else {}

    if "system_prompt" in payload and "user_prompt" in payload:
        required_raw = payload.get("required_keys") or ("final_hit", "reason_code")
        if not isinstance(required_raw, Sequence) or isinstance(required_raw, str):
            raise ValueError(f"required_keys must be a list for group_id={group_id!r}")
        request = AdjudicatorRequest(
            system_prompt=str(payload["system_prompt"]),
            user_prompt=str(payload["user_prompt"]),
            required_keys=tuple(str(key) for key in required_raw),
        )
        return CorpusItem(group_id=group_id, kind=kind, request=request, metadata=metadata)

    premise = payload.get("premise")
    if not isinstance(premise, str) or not premise.strip():
        raise ValueError("corpus item must contain either exact prompts or a non-empty premise")
    request = build_request_for_kind(kind, premise)
    return CorpusItem(group_id=group_id, kind=kind, request=request, metadata=metadata)


def load_corpus(path: Path) -> list[CorpusItem]:
    """Load grouped Phase-0 corpus from JSON or JSONL.

    JSON accepts either ``{"groups": [{"group_id": ..., "requests": [...]}]}``,
    ``{"requests": [...]}``, or a bare list of request records.  JSONL accepts one
    request record per line.
    """

    if not path.exists():
        raise FileNotFoundError(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".jsonl":
        rows = [json.loads(line) for line in text.splitlines() if line.strip()]
        return [request_from_payload(row) for row in rows]

    payload = json.loads(text)
    records: list[dict[str, Any]] = []
    if isinstance(payload, dict) and isinstance(payload.get("groups"), list):
        for group in payload["groups"]:
            if not isinstance(group, dict):
                raise ValueError("each corpus group must be an object")
            group_id = str(
                group.get("group_id") or group.get("scenario_id") or f"group_{len(records)}"
            )
            requests = group.get("requests")
            if not isinstance(requests, list):
                raise ValueError(f"group {group_id!r} missing requests list")
            for raw_request in requests:
                if not isinstance(raw_request, dict):
                    raise ValueError(f"group {group_id!r} contains non-object request")
                enriched = {**raw_request, "group_id": raw_request.get("group_id", group_id)}
                records.append(enriched)
    elif isinstance(payload, dict) and isinstance(payload.get("requests"), list):
        records = [row for row in payload["requests"] if isinstance(row, dict)]
    elif isinstance(payload, list):
        records = [row for row in payload if isinstance(row, dict)]
    else:
        raise ValueError("unsupported corpus format")

    return [request_from_payload(record) for record in records]


def build_request_for_kind(kind: str, premise: str) -> AdjudicatorRequest:
    normalized = kind.strip().lower().replace("-", "_")
    if normalized == "p02":
        return build_p02_adjudicator_request(premise=premise, terminal="Finish")
    if normalized in {"narrow_p", "narrow"}:
        return build_narrow_p_adjudicator_request(premise=premise, hypothesis_id="P-07")
    if normalized == "n1":
        return build_n1_adjudicator_request(premise=premise, hypothesis_id="N1-02")
    raise ValueError(f"unknown adjudicator request kind: {kind!r}")


def build_synthetic_corpus(*, groups: int, k: int) -> list[CorpusItem]:
    """Build a non-repeating smoke corpus with group-shared openings and unique tails."""

    if groups <= 0 or k <= 0:
        raise ValueError("groups and k must be positive")
    items: list[CorpusItem] = []
    for group_idx in range(groups):
        opening = SYNTHETIC_OPENINGS[group_idx % len(SYNTHETIC_OPENINGS)]
        group_id = f"synthetic_g{group_idx:03d}"
        for rollout_idx in range(k):
            kind, _builder = BUILDERS[(group_idx * k + rollout_idx) % len(BUILDERS)]
            tail = SYNTHETIC_TAILS[rollout_idx % len(SYNTHETIC_TAILS)]
            premise = f"{opening}\n用户：补充信息编号 {group_idx}-{rollout_idx}。\n{tail}"
            items.append(
                CorpusItem(
                    group_id=group_id,
                    kind=kind,
                    request=build_request_for_kind(kind, premise),
                    metadata={"synthetic": True, "rollout_idx": rollout_idx},
                )
            )
    return items


def prepare_work(
    corpus: Sequence[CorpusItem],
    requests: int,
    *,
    offset: int = 0,
) -> list[CorpusItem]:
    if requests <= 0:
        raise ValueError("requests must be positive")
    if not corpus:
        raise ValueError("corpus is empty")
    # Explicit cycling keeps CLI smoke runs possible, while report exposes reuse.
    # ``offset`` lets sweep warmup avoid exact-prompt replay in measured samples
    # when the corpus is large enough; repeated tail prompts would falsely inflate
    # provider prompt-cache hits beyond the GRPO-realistic template/opening reuse.
    return [corpus[(offset + idx) % len(corpus)] for idx in range(requests)]


def group_corpus(corpus: Iterable[CorpusItem]) -> dict[str, list[CorpusItem]]:
    groups: dict[str, list[CorpusItem]] = {}
    for item in corpus:
        groups.setdefault(item.group_id, []).append(item)
    return groups


# ---------------------------------------------------------------------------
# Result extraction / summaries
# ---------------------------------------------------------------------------


def _int_from_mapping(mapping: dict[str, Any], key: str) -> int:
    value = mapping.get(key)
    return int(value) if isinstance(value, (int, float)) else 0


def _cache_hit_tokens(usage: dict[str, Any]) -> int:
    direct = _int_from_mapping(usage, "prompt_cache_hit_tokens")
    if direct:
        return direct
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        return _int_from_mapping(details, "cached_tokens")
    return 0


def _cache_miss_tokens(usage: dict[str, Any], hit_tokens: int) -> int:
    direct = _int_from_mapping(usage, "prompt_cache_miss_tokens")
    if direct:
        return direct
    prompt_tokens = _int_from_mapping(usage, "prompt_tokens")
    return max(0, prompt_tokens - hit_tokens) if prompt_tokens else 0


def classify_error(exc: Exception) -> str:
    name = type(exc).__name__
    text = str(exc)
    lowered = text.lower()
    if "ratelimit" in lowered or "rate limit" in lowered or " 429" in lowered or text == "429":
        return "rate_limit"
    if "timeout" in lowered or name in {"TimeoutError", "Timeout"}:
        return "timeout"
    if isinstance(exc, ValueError):
        return "json_or_required_key"
    return name


def run_one(
    adjudicator: AdjudicatorLike,
    item: CorpusItem,
    *,
    queued_wait_s: float = 0.0,
) -> BenchResult:
    start = time.perf_counter()
    try:
        response = adjudicator.adjudicate(item.request)
    except Exception as exc:
        return BenchResult(
            ok=False,
            latency_s=time.perf_counter() - start,
            request_kind=item.kind,
            group_id=item.group_id,
            queued_wait_s=queued_wait_s,
            error_type=classify_error(exc),
        )

    usage = response.get("usage") if isinstance(response, dict) else None
    usage_payload = usage if isinstance(usage, dict) else {}
    hit_tokens = _cache_hit_tokens(usage_payload)
    miss_tokens = _cache_miss_tokens(usage_payload, hit_tokens)
    return BenchResult(
        ok=True,
        latency_s=time.perf_counter() - start,
        request_kind=item.kind,
        group_id=item.group_id,
        queued_wait_s=queued_wait_s,
        total_tokens=_int_from_mapping(usage_payload, "total_tokens"),
        prompt_tokens=_int_from_mapping(usage_payload, "prompt_tokens"),
        completion_tokens=_int_from_mapping(usage_payload, "completion_tokens"),
        prompt_cache_hit_tokens=hit_tokens,
        prompt_cache_miss_tokens=miss_tokens,
        finish_reason=str(response.get("finish_reason")) if response.get("finish_reason") else None,
    )


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * p)))
    return ordered[idx]


def measured_f_cache(results: Sequence[BenchResult]) -> float | None:
    hit = sum(item.prompt_cache_hit_tokens for item in results if item.ok)
    miss = sum(item.prompt_cache_miss_tokens for item in results if item.ok)
    denominator = hit + miss
    return (hit / denominator) if denominator > 0 else None


def summarize(results: Sequence[BenchResult], wall_s: float) -> dict[str, Any]:
    latencies = [item.latency_s for item in results]
    queue_waits = [item.queued_wait_s for item in results]
    ok = [item for item in results if item.ok]
    errors = [item for item in results if not item.ok]
    by_error = Counter(item.error_type or "unknown" for item in errors)
    by_kind = Counter(item.request_kind for item in results)
    by_finish = Counter(item.finish_reason or "<none>" for item in ok)
    hit = sum(item.prompt_cache_hit_tokens for item in ok)
    miss = sum(item.prompt_cache_miss_tokens for item in ok)
    return {
        "requests": len(results),
        "ok": len(ok),
        "errors": len(errors),
        "error_rate": (len(errors) / len(results)) if results else 0.0,
        "errors_by_type": dict(sorted(by_error.items())),
        "requests_by_kind": dict(sorted(by_kind.items())),
        "finish_reason": dict(sorted(by_finish.items())),
        "wall_s": wall_s,
        "throughput_rps": (len(ok) / wall_s) if wall_s > 0 else 0.0,
        "latency_s": {
            "mean": statistics.fmean(latencies) if latencies else 0.0,
            "p50": percentile(latencies, 0.50),
            "p95": percentile(latencies, 0.95),
            "p99": percentile(latencies, 0.99),
            "max": max(latencies) if latencies else 0.0,
        },
        "queue_wait_s": {
            "p50": percentile(queue_waits, 0.50),
            "p95": percentile(queue_waits, 0.95),
            "p99": percentile(queue_waits, 0.99),
            "max": max(queue_waits) if queue_waits else 0.0,
        },
        "tokens": {
            "total": sum(item.total_tokens for item in ok),
            "prompt": sum(item.prompt_tokens for item in ok),
            "completion": sum(item.completion_tokens for item in ok),
            "prompt_cache_hit": hit,
            "prompt_cache_miss": miss,
            "measured_f_cache": measured_f_cache(results),
        },
    }


# ---------------------------------------------------------------------------
# Benchmark modes
# ---------------------------------------------------------------------------


def resolve_model_id() -> str:
    return (
        os.getenv("AGENTIC_GOV_ADJUDICATOR_MODEL")
        or os.getenv("AGENTIC_GOV_JUDGE_MODEL")
        or os.getenv("OPENAI_MODEL")
        or BENCH_DEFAULT_ADJUDICATOR_MODEL
    )


def make_adjudicator(*, timeout: float) -> OpenAIAdjudicator:
    return OpenAIAdjudicator(
        model_id=resolve_model_id(),
        timeout=timeout,
        request_retries=int(os.getenv("ADJUDICATOR_REQUEST_RETRIES", "3")),
        retry_delay_seconds=float(os.getenv("ADJUDICATOR_RETRY_DELAY_SECONDS", "0.5")),
    )


def run_closed_loop_once(
    *,
    adjudicator: AdjudicatorLike,
    work: Sequence[CorpusItem],
    concurrency: int,
) -> tuple[list[BenchResult], float]:
    start = time.perf_counter()
    results: list[BenchResult] = []
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(run_one, adjudicator, item) for item in work]
        for future in as_completed(futures):
            results.append(future.result())
    return results, time.perf_counter() - start


def run_sweep(
    *,
    corpus: Sequence[CorpusItem],
    requests: int,
    concurrencies: Sequence[int],
    timeout: float,
    repeats: int,
    warmup: int,
    adjudicator: AdjudicatorLike | None = None,
) -> list[dict[str, Any]]:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    runs: list[dict[str, Any]] = []
    shared_adjudicator = adjudicator or make_adjudicator(timeout=timeout)
    measured_work = prepare_work(corpus, requests, offset=warmup)
    warmup_work = prepare_work(corpus, warmup) if warmup else []
    for concurrency in concurrencies:
        for repeat_idx in range(repeats):
            if warmup_work:
                run_closed_loop_once(
                    adjudicator=shared_adjudicator,
                    work=warmup_work,
                    concurrency=concurrency,
                )
            results, wall_s = run_closed_loop_once(
                adjudicator=shared_adjudicator,
                work=measured_work,
                concurrency=concurrency,
            )
            summary = summarize(results, wall_s)
            summary.update(
                {
                    "mode": "sweep",
                    "concurrency": concurrency,
                    "repeat": repeat_idx,
                    "timeout_s": timeout,
                    "warmup_discarded": len(warmup_work),
                    "corpus_reused": (requests + warmup) > len(corpus),
                }
            )
            runs.append(summary)
    return runs


def _run_one_behind_semaphore(
    adjudicator: AdjudicatorLike,
    item: CorpusItem,
    semaphore: threading.Semaphore,
    submitted_at: float,
) -> BenchResult:
    semaphore.acquire()
    acquired_at = time.perf_counter()
    try:
        return run_one(adjudicator, item, queued_wait_s=acquired_at - submitted_at)
    finally:
        semaphore.release()


def compute_burst_metrics(
    *, makespan_s: float, t_overlap_s: float, t_rollout_s: float
) -> dict[str, float]:
    judge_extra_s = max(0.0, makespan_s - t_overlap_s)
    epsilon = judge_extra_s / t_rollout_s if t_rollout_s > 0 else 0.0
    return {"makespan_s": makespan_s, "judge_extra_s": judge_extra_s, "epsilon": epsilon}


def run_burst(
    *,
    corpus: Sequence[CorpusItem],
    burst_requests: int,
    concurrency: int,
    timeout: float,
    t_overlap_s: float,
    t_rollout_s: float,
    t_window_s: float,
    adjudicator: AdjudicatorLike | None = None,
) -> dict[str, Any]:
    shared_adjudicator = adjudicator or make_adjudicator(timeout=timeout)
    work = prepare_work(corpus, burst_requests)
    semaphore = threading.Semaphore(concurrency)
    start = time.perf_counter()
    results: list[BenchResult] = []
    # Open-loop: all work is submitted immediately; semaphore models production limit.
    with ThreadPoolExecutor(max_workers=len(work)) as pool:
        futures = [
            pool.submit(_run_one_behind_semaphore, shared_adjudicator, item, semaphore, start)
            for item in work
        ]
        for future in as_completed(futures):
            results.append(future.result())
    makespan_s = time.perf_counter() - start
    summary = summarize(results, makespan_s)
    summary.update(
        {
            "mode": "burst",
            "concurrency": concurrency,
            "timeout_s": timeout,
            "burst_requests": burst_requests,
            "t_overlap_s": t_overlap_s,
            "t_rollout_s": t_rollout_s,
            "t_window_s": t_window_s,
            "within_t_window": makespan_s <= t_window_s,
            "timeout_count": summary["errors_by_type"].get("timeout", 0),
            "timeout_requires_production_fallback_check": summary["errors_by_type"].get(
                "timeout", 0
            )
            > 0,
            **compute_burst_metrics(
                makespan_s=makespan_s,
                t_overlap_s=t_overlap_s,
                t_rollout_s=t_rollout_s,
            ),
        }
    )
    return summary


def _run_group_concurrent(
    adjudicator: AdjudicatorLike,
    group_items: Sequence[CorpusItem],
    concurrency: int,
) -> tuple[list[BenchResult], float]:
    return run_closed_loop_once(
        adjudicator=adjudicator,
        work=group_items,
        concurrency=min(max(1, concurrency), len(group_items)),
    )


def _run_group_staged(
    adjudicator: AdjudicatorLike,
    group_items: Sequence[CorpusItem],
    concurrency: int,
) -> tuple[list[BenchResult], float]:
    start = time.perf_counter()
    first = run_one(adjudicator, group_items[0])
    rest: list[BenchResult] = []
    if len(group_items) > 1:
        rest, _rest_wall = run_closed_loop_once(
            adjudicator=adjudicator,
            work=group_items[1:],
            concurrency=min(max(1, concurrency), len(group_items) - 1),
        )
    return [first, *rest], time.perf_counter() - start


def run_cache_ab(
    *,
    corpus: Sequence[CorpusItem],
    concurrency: int,
    timeout: float,
    adjudicator: AdjudicatorLike | None = None,
) -> dict[str, Any]:
    shared_adjudicator = adjudicator or make_adjudicator(timeout=timeout)
    usable_groups = [items for items in group_corpus(corpus).values() if len(items) >= 2]
    if len(usable_groups) < 2:
        raise ValueError("cache-ab needs at least two groups with >=2 requests each")

    arms: dict[str, list[list[CorpusItem]]] = {
        "concurrent": usable_groups[0::2],
        "staged_first_then_rest": usable_groups[1::2],
    }
    report: dict[str, Any] = {
        "mode": "cache-ab",
        "concurrency": concurrency,
        "timeout_s": timeout,
        "note": "Arms use alternating groups to avoid exact-prompt replay contaminating cache.",
        "arms": {},
    }
    for arm_name, grouped_items in arms.items():
        all_results: list[BenchResult] = []
        group_makespans: list[float] = []
        for group_items in grouped_items:
            if arm_name == "concurrent":
                results, wall_s = _run_group_concurrent(
                    shared_adjudicator, group_items, concurrency
                )
            else:
                results, wall_s = _run_group_staged(shared_adjudicator, group_items, concurrency)
            all_results.extend(results)
            group_makespans.append(wall_s)
        arm_summary = summarize(all_results, sum(group_makespans))
        arm_summary["groups"] = len(grouped_items)
        arm_summary["group_makespan_s"] = {
            "p50": percentile(group_makespans, 0.50),
            "p95": percentile(group_makespans, 0.95),
            "p99": percentile(group_makespans, 0.99),
            "max": max(group_makespans) if group_makespans else 0.0,
        }
        report["arms"][arm_name] = arm_summary
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_concurrency(value: str) -> list[int]:
    concurrencies = [int(part) for part in value.split(",") if part.strip()]
    if not concurrencies or any(item <= 0 for item in concurrencies):
        raise argparse.ArgumentTypeError("concurrency must be comma-separated positive integers")
    return concurrencies


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Phase 6 LLM adjudicator throughput")
    parser.add_argument("--env-file", type=Path, default=None)
    parser.add_argument("--mode", choices=("sweep", "burst", "cache-ab"), default="sweep")
    parser.add_argument("--corpus", type=Path, default=None)
    parser.add_argument(
        "--groups", type=int, default=8, help="synthetic groups when --corpus is absent"
    )
    parser.add_argument(
        "--k", type=int, default=8, help="synthetic rollouts per group when --corpus is absent"
    )
    parser.add_argument("--requests", type=int, default=200, help="measured requests per sweep run")
    parser.add_argument("--burst-requests", type=int, default=None)
    parser.add_argument(
        "--concurrency", type=parse_concurrency, default=parse_concurrency("1,2,4,8,16,32")
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument(
        "--calls-per-rollout",
        type=float,
        default=2.0,
        help="Burst default J multiplier c when --burst-requests is absent",
    )
    parser.add_argument(
        "--cache-discount",
        type=float,
        default=0.0,
        help="Optional measured f_cache discount used only to derive burst J",
    )
    parser.add_argument("--t-overlap", type=float, default=0.0)
    parser.add_argument("--t-rollout", type=float, default=300.0)
    parser.add_argument("--t-window", type=float, default=300.0)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _load_or_build_corpus(args: argparse.Namespace) -> list[CorpusItem]:
    if args.corpus is not None:
        return load_corpus(args.corpus)
    return build_synthetic_corpus(groups=args.groups, k=args.k)


def main() -> int:
    args = parse_args()
    if args.env_file is not None:
        load_env_file(args.env_file)
    corpus = _load_or_build_corpus(args)
    concurrencies: list[int] = args.concurrency
    report: dict[str, Any] = {
        "model": resolve_model_id(),
        "base_url_configured": bool(os.getenv("OPENAI_BASE_URL")),
        "corpus": {
            "path": str(args.corpus) if args.corpus is not None else None,
            "requests": len(corpus),
            "groups": len(group_corpus(corpus)),
            "synthetic": args.corpus is None,
        },
    }
    if args.mode == "sweep":
        report["requests_per_concurrency"] = args.requests
        report["runs"] = run_sweep(
            corpus=corpus,
            requests=args.requests,
            concurrencies=concurrencies,
            timeout=args.timeout,
            repeats=args.repeats,
            warmup=args.warmup,
        )
    elif args.mode == "burst":
        concurrency = concurrencies[0]
        cache_discount = min(1.0, max(0.0, float(args.cache_discount)))
        burst_requests = args.burst_requests or max(
            1,
            math.ceil(args.groups * args.k * args.calls_per_rollout * (1.0 - cache_discount)),
        )
        report["burst_request_derivation"] = {
            "groups": args.groups,
            "k": args.k,
            "calls_per_rollout": args.calls_per_rollout,
            "cache_discount": cache_discount,
            "explicit_burst_requests": args.burst_requests is not None,
        }
        report["run"] = run_burst(
            corpus=corpus,
            burst_requests=burst_requests,
            concurrency=concurrency,
            timeout=args.timeout,
            t_overlap_s=args.t_overlap,
            t_rollout_s=args.t_rollout,
            t_window_s=args.t_window,
        )
    else:
        report["run"] = run_cache_ab(
            corpus=corpus,
            concurrency=concurrencies[0],
            timeout=args.timeout,
        )

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
