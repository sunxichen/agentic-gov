"""Adjudicator usage/cost telemetry for Phase 6 runs."""

from __future__ import annotations

import os
from typing import Any, cast

DEFAULT_DEEPSEEK_V4_FLASH_PRICES = {
    "input_cache_hit_rmb_per_mtok": 0.02,
    "input_cache_miss_rmb_per_mtok": 1.0,
    "output_rmb_per_mtok": 2.0,
}


def deepseek_v4_flash_prices_from_env() -> dict[str, float]:
    return {
        "input_cache_hit_rmb_per_mtok": float(
            os.getenv(
                "DEEPSEEK_V4_FLASH_INPUT_CACHE_HIT_RMB_PER_MTOK",
                str(DEFAULT_DEEPSEEK_V4_FLASH_PRICES["input_cache_hit_rmb_per_mtok"]),
            )
        ),
        "input_cache_miss_rmb_per_mtok": float(
            os.getenv(
                "DEEPSEEK_V4_FLASH_INPUT_CACHE_MISS_RMB_PER_MTOK",
                str(DEFAULT_DEEPSEEK_V4_FLASH_PRICES["input_cache_miss_rmb_per_mtok"]),
            )
        ),
        "output_rmb_per_mtok": float(
            os.getenv(
                "DEEPSEEK_V4_FLASH_OUTPUT_RMB_PER_MTOK",
                str(DEFAULT_DEEPSEEK_V4_FLASH_PRICES["output_rmb_per_mtok"]),
            )
        ),
    }


def estimate_deepseek_v4_flash_cost_rmb(
    usage: dict[str, Any], prices: dict[str, float] | None = None
) -> float:
    price = prices or DEFAULT_DEEPSEEK_V4_FLASH_PRICES
    cache_hit = int(usage.get("prompt_cache_hit_tokens") or 0)
    cache_miss = int(usage.get("prompt_cache_miss_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or 0)
    # Some providers expose prompt_tokens but not split cache hit/miss fields.
    unsplit_prompt = max(0, prompt_tokens - cache_hit - cache_miss)
    return (
        cache_hit * price["input_cache_hit_rmb_per_mtok"]
        + (cache_miss + unsplit_prompt) * price["input_cache_miss_rmb_per_mtok"]
        + completion_tokens * price["output_rmb_per_mtok"]
    ) / 1_000_000


def adjudicator_metrics_from_stats(stats: dict[str, Any]) -> dict[str, float]:
    usage_raw = stats.get("usage")
    usage = cast(dict[str, Any], usage_raw) if isinstance(usage_raw, dict) else {}
    cost = estimate_deepseek_v4_flash_cost_rmb(usage, deepseek_v4_flash_prices_from_env())
    metrics: dict[str, float] = {
        "adjudicator/requests_total": float(stats.get("requests_total") or 0),
        "adjudicator/cache_entries": float(stats.get("cache_entries") or 0),
        "adjudicator/cache_hits": float(stats.get("cache_hits") or 0),
        "adjudicator/cache_misses": float(stats.get("cache_misses") or 0),
        "adjudicator/live_calls": float(stats.get("live_calls") or 0),
        "adjudicator/provider_prompt_cache_hit_tokens": float(
            usage.get("prompt_cache_hit_tokens") or 0
        ),
        "adjudicator/provider_prompt_cache_miss_tokens": float(
            usage.get("prompt_cache_miss_tokens") or 0
        ),
        "adjudicator/prompt_tokens": float(usage.get("prompt_tokens") or 0),
        "adjudicator/completion_tokens": float(usage.get("completion_tokens") or 0),
        "adjudicator/estimated_cost_rmb": cost,
        "adjudicator/failures": float(stats.get("failures") or 0),
        "adjudicator/local_fallback_after_error": float(
            stats.get("local_fallback_after_error") or 0
        ),
    }
    by_shape_raw = stats.get("by_result_shape")
    by_shape = cast(dict[str, Any], by_shape_raw) if isinstance(by_shape_raw, dict) else {}
    for key, count in by_shape.items():
        metrics[f"adjudicator/by_result_shape/{key}"] = float(count)
    by_hypothesis_raw = stats.get("by_hypothesis")
    by_hypothesis = (
        cast(dict[str, Any], by_hypothesis_raw) if isinstance(by_hypothesis_raw, dict) else {}
    )
    for key, count in by_hypothesis.items():
        metrics[f"adjudicator/by_hypothesis/{key}"] = float(count)
    return metrics


__all__ = [
    "adjudicator_metrics_from_stats",
    "deepseek_v4_flash_prices_from_env",
    "estimate_deepseek_v4_flash_cost_rmb",
]
