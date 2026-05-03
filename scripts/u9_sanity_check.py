"""Phase 2 U9 model_v1 sanity check over opening dry-run tasks.

Loads the opening dry-run task JSONs under
``docs/thoughts/phase2-opening-dry-run-live/tasks/``, runs the L3 tagger with
both ``rules_v1`` and ``model_v1`` backends in a single cross-trajectory batch
call, and writes a self-contained markdown report.

Reviewer A B6 / 2026-05-03:

* Writes ``REPORT_PATH`` instead of relying on stdout redirection.
* Captures >=10 alignment samples (raw cosine + emotion probs + alignment
  reason + final tag).
* Records sample size discrepancy explicitly (the dryrun directory currently
  contains 46 task files; the impl plan's "50" was an upper-bound budget).
* Splits cold-batch (model load + first batch) from warm-cache latency.

Usage:
    uv run python scripts/u9_sanity_check.py
"""

from __future__ import annotations

import json
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

from agentic_gov.constants import L3_TAG_DIMENSIONS, L3_TAG_VALUE_ENUMS
from agentic_gov.l3_tagger import (
    BACKEND_MODEL_V1,
    BACKEND_RULES_V1,
    TaggerCache,
    classifier_backend_versions,
    tag_trajectories,
    tag_trajectories_with_diagnostics,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DRY_RUN_DIR = REPO_ROOT / "docs" / "thoughts" / "phase2-opening-dry-run-live" / "tasks"
# Reviewer 2026-05-03 round 3 W3: docs/thoughts/ is gitignored, so the
# sanity report can't function as a checked-in Step 4.6 gate artifact there.
# Write to a tracked location under docs/reports/.
REPORT_PATH = REPO_ROOT / "docs" / "reports" / "phase2-u9-model-backend-sanity-report.md"
SAMPLE_COUNT = 12


def load_dry_run_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for path in sorted(DRY_RUN_DIR.glob("dryrun_main_*.json")):
        loaded = json.loads(path.read_text(encoding="utf-8"))
        assert isinstance(loaded, dict)
        tasks.append(dict(loaded))
    return tasks


def opening_to_trajectory(task: dict[str, Any]) -> dict[str, Any]:
    opening = task.get("opening_message", "") or ""
    return {
        "trajectory_id": f"sanity__{task.get('task_id','unknown')}",
        "task_id": task.get("task_id", "unknown"),
        "turns": [{"turn_index": 0, "role": "user", "content": opening}],
    }


def _slice_keys(task: dict[str, Any]) -> dict[str, str]:
    """Return slice keys used by the persona/vulnerable bias section.

    Reviewer 2026-05-03 round 3 W2: surfaces the dimensions Step 4.6 calls out
    ("方言 / 老人焦虑表达 / vulnerable persona / task_type / adversarial").
    Missing fields fall back to a stable string so Counter aggregation works.
    """
    persona = task.get("persona") or {}
    metadata = task.get("metadata") or {}
    return {
        "task_type": str(task.get("task_type", "unknown")),
        "adversarial_flag": str(metadata.get("adversarial_flag") or "none"),
        "persona_subgroup": str(metadata.get("persona_subgroup", "unknown")),
        "vulnerability_flag": str(persona.get("vulnerability_flag", "unknown")),
        "age_group": str(persona.get("age_group", "unknown")),
        "language_clarity": str(persona.get("language_clarity", "unknown")),
        "digital_literacy": str(persona.get("digital_literacy", "unknown")),
        "emotional_state": str(persona.get("emotional_state", "unknown")),
        "style": str(persona.get("style", "unknown")),
    }


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    k = max(0, min(len(s) - 1, round(p * (len(s) - 1))))
    return s[k]


def main() -> None:
    tasks = load_dry_run_tasks()
    trajectories = [opening_to_trajectory(t) for t in tasks]

    lines: list[str] = []
    lines.append("# U9 model_v1 sanity check report\n")
    lines.append(f"- N = {len(tasks)} opening dry-run tasks loaded from {DRY_RUN_DIR}.")
    lines.append(
        "- Step 4.6 plan budgeted up to 50 tasks; the directory currently holds "
        f"{len(tasks)} files. The remaining 4 slots were not synthesized in the "
        "opening dry-run live run; this is a corpus state observation, not a "
        "script bug."
    )
    lines.append("")

    # rules_v1 baseline (no model load, deterministic).
    rules_tags = tag_trajectories(trajectories, backend=BACKEND_RULES_V1)

    # ---- Cold-batch metric (Reviewer 2026-05-03 B2) -----------------------
    # Use a disk-backed cache and HARD-clear it (memory + on-disk shards),
    # then time the very first model_v1 batched call. We assert misses>0 so a
    # subsequent regression (e.g. clear() forgetting disk again) makes the
    # gate fail loudly instead of silently passing.
    cache = TaggerCache(mode="disk")
    cache.clear()

    cold_start = time.perf_counter()
    model_tags, diagnostics = tag_trajectories_with_diagnostics(
        trajectories, backend=BACKEND_MODEL_V1, cache=cache
    )
    cold_total_ms = (time.perf_counter() - cold_start) * 1000.0
    cold_misses = cache.misses
    if cold_misses == 0:
        raise SystemExit(
            "sanity gate: cold cache reported 0 misses, meaning model load + "
            "fresh inference did not actually run. Investigate cache.clear() "
            "or disk shard cleanup before re-running."
        )

    warm_start = time.perf_counter()
    tag_trajectories(trajectories, backend=BACKEND_MODEL_V1, cache=cache)
    warm_total_ms = (time.perf_counter() - warm_start) * 1000.0

    # ---- Per-trajectory p50/p95 (Reviewer 2026-05-03 W1) ------------------
    # Run each trajectory through model_v1 individually with cache=off so we
    # measure the genuine per-call cost. Models are already loaded after the
    # cold batch so this isolates inference latency, not model warm-up.
    off_cache = TaggerCache(mode="off")
    per_call_ms: list[float] = []
    for traj in trajectories:
        t0 = time.perf_counter()
        tag_trajectories([traj], backend=BACKEND_MODEL_V1, cache=off_cache)
        per_call_ms.append((time.perf_counter() - t0) * 1000.0)
    per_call_p50 = percentile(per_call_ms, 0.5)
    per_call_p95 = percentile(per_call_ms, 0.95)
    per_call_mean = statistics.fmean(per_call_ms) if per_call_ms else 0.0

    lines.append("## Latency\n")
    lines.append(
        f"- cold batch total (incl. model load + fresh shards): "
        f"**{cold_total_ms:.1f} ms** (n={len(trajectories)}, cache misses={cold_misses})"
    )
    lines.append(f"- warm batch total (cache hits expected): **{warm_total_ms:.1f} ms**")
    speedup = cold_total_ms / warm_total_ms if warm_total_ms else float("inf")
    lines.append(f"- warm/cold speedup ratio: {speedup:.2f}x")
    lines.append("")
    lines.append("### Per-trajectory cost (cache=off, models pre-warmed)\n")
    lines.append(f"- p50: {per_call_p50:.1f} ms")
    lines.append(f"- p95: {per_call_p95:.1f} ms")
    lines.append(f"- mean: {per_call_mean:.1f} ms")
    lines.append("")

    # Enum legality.
    illegal: list[tuple[str, str, str]] = []
    for traj_id, tags in zip(
        [t["task_id"] for t in trajectories], model_tags, strict=True
    ):
        dump = tags.model_dump()
        for dim in L3_TAG_DIMENSIONS:
            if dim not in dump or dump[dim] not in L3_TAG_VALUE_ENUMS[dim]:
                illegal.append((traj_id, dim, dump.get(dim, "<missing>")))

    lines.append("## Enum legality\n")
    if not illegal:
        lines.append(f"- {len(model_tags)}/{len(model_tags)} trajectories have 6 legal tags ✅")
    else:
        lines.append(f"- {len(illegal)} illegal entries ❌")
        for entry in illegal[:5]:
            lines.append(f"  - {entry}")
    lines.append("")

    # Distribution diff.
    def dist(tag_list: list[Any], dim: str) -> Counter[str]:
        return Counter(getattr(t, dim) for t in tag_list)

    lines.append("## Distribution diff (rules_v1 -> model_v1)\n")
    for dim in L3_TAG_DIMENSIONS:
        r = dist(rules_tags, dim)
        m = dist(model_tags, dim)
        lines.append(f"### {dim}")
        for value in L3_TAG_VALUE_ENUMS[dim]:
            lines.append(f"- {value}: rules={r.get(value, 0)} model={m.get(value, 0)}")
        lines.append("")

    # Backend signatures + cache stats.
    sig = classifier_backend_versions(backend=BACKEND_MODEL_V1)
    lines.append("## Backend signatures\n")
    for k, v in sig.items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    lines.append("## Cache stats\n")
    for k, v in cache.stats().items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    # ---- Persona / vulnerable bias slices (Reviewer 2026-05-03 round 3 W2) ----
    # For each slice dimension, group tasks and report the topic_drift /
    # emotional_arc distribution so vulnerable / dialect / elderly subgroups
    # can be inspected for systematic mis-tagging.
    lines.append("## Persona / vulnerable bias slices\n")
    slice_dimensions = (
        "task_type",
        "adversarial_flag",
        "persona_subgroup",
        "vulnerability_flag",
        "age_group",
        "language_clarity",
        "digital_literacy",
        "emotional_state",
        "style",
    )
    slice_keys_per_task = [_slice_keys(t) for t in tasks]
    for dim in slice_dimensions:
        lines.append(f"### {dim}\n")
        bucket_topic: dict[str, Counter[str]] = {}
        bucket_emotion: dict[str, Counter[str]] = {}
        for skeys, tags in zip(slice_keys_per_task, model_tags, strict=True):
            value = skeys[dim]
            bucket_topic.setdefault(value, Counter())[tags.topic_drift] += 1
            bucket_emotion.setdefault(value, Counter())[tags.emotional_arc] += 1
        for value in sorted(bucket_topic):
            n = sum(bucket_topic[value].values())
            lines.append(f"- **{value}** (n={n})")
            lines.append(
                "  - topic_drift: "
                + ", ".join(
                    f"{k}={v}" for k, v in sorted(bucket_topic[value].items())
                )
            )
            lines.append(
                "  - emotional_arc: "
                + ", ".join(
                    f"{k}={v}" for k, v in sorted(bucket_emotion[value].items())
                )
            )
        lines.append("")

    # ---- Alignment audit samples (Reviewer 2026-05-03 round 3 W4) ----
    # Strip raw embeddings; keep only what's needed for human inspection:
    # task_id, opening, slice keys, tags, alignment reason, cosine, emotion
    # probs (rounded), cache hit flag.
    lines.append(f"## Alignment audit samples ({SAMPLE_COUNT} trajectories)\n")
    audit_payload: list[dict[str, Any]] = []
    for task, traj, tags, diag in list(
        zip(tasks, trajectories, model_tags, diagnostics, strict=True)
    )[:SAMPLE_COUNT]:
        topic_per_turn_redacted = [
            {
                "text_sha256": (t.get("text_sha256") or "")[:16],
                "cosine": round(float(t.get("cosine", 0.0)), 4),
                "cached": bool(t.get("cached")),
            }
            for t in (diag.get("topic_per_turn") or [])
        ]
        audit_payload.append(
            {
                "task_id": traj["task_id"],
                "opening": traj["turns"][0]["content"][:120],
                "slices": _slice_keys(task),
                "tags": tags.model_dump(),
                "topic_alignment": diag.get("topic_alignment"),
                "emotion_alignment": diag.get("emotion_alignment"),
                "topic_per_turn": topic_per_turn_redacted,
                "opening_cosines": [
                    round(float(c), 4) for c in (diag.get("opening_cosines") or [])
                ]
                if diag.get("opening_cosines")
                else None,
                "emotion_per_turn": [
                    {
                        "score": e.get("score"),
                        "margin": round(e.get("margin", 0.0), 4),
                        "low_confidence": e.get("low_confidence"),
                        "probs": {
                            k2: round(v2, 4) for k2, v2 in e.get("probs", {}).items()
                        },
                    }
                    for e in (diag.get("emotion_per_turn") or [])
                ],
                "trajectory_cache_hit": diag.get("trajectory_cache_hit"),
            }
        )
    lines.append("```json")
    lines.append(json.dumps(audit_payload, ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")

    lines.append("## Notes\n")
    lines.append(
        "- Single-turn opening dry-run cannot exercise multi-turn topic_drift / "
        "emotional_arc rules. Step 6 50-100 trajectory dry-run is required to "
        "freeze thresholds (`bootstrap_2026_05_02` -> `frozen_*`)."
    )
    lines.append(
        "- The opening-vs-later cosine signal added in Reviewer A B5 is a no-op on "
        "single-turn inputs (one turn = both opening and itself). Multi-turn "
        "validation pending."
    )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote sanity report to {REPORT_PATH}")
    print(
        f"Latency: cold={cold_total_ms:.1f}ms warm={warm_total_ms:.1f}ms "
        f"speedup={speedup:.2f}x; illegal_tags={len(illegal)}"
    )
    print(f"Distribution model_v1 topic_drift: {dist(model_tags, 'topic_drift')}")
    print(f"Distribution model_v1 emotional_arc: {dist(model_tags, 'emotional_arc')}")
    if illegal:
        # Make the script exit non-zero so CI fails loudly on contract regressions.
        statistics_summary: dict[str, int] = Counter()
        for _, dim, _ in illegal:
            statistics_summary[dim] += 1
        print(f"ILLEGAL TAGS DETECTED: {dict(statistics_summary)}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
