"""Run a lightweight L3 tagger validation/audit pass on Step 6 trajectories."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from agentic_gov.l3_tagger import TaggerCache, tag_trajectories_with_diagnostics

L3_DIMENSIONS = (
    "turn_count_bucket",
    "info_release_pattern",
    "topic_drift",
    "correction_pattern",
    "emotional_arc",
    "utterance_length_profile",
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step6-out-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("model_v1", "rules_v1"), default="model_v1")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--sample-per-label", type=int, default=5)
    parser.add_argument("--cache-dir", type=Path, default=None)
    return parser


def _load_trajectories(step6_out_dir: Path, *, limit: int | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted((step6_out_dir / "trajectories").glob("*.json")):
        records.append(json.loads(path.read_text(encoding="utf-8")))
        if limit is not None and len(records) >= limit:
            break
    return records


def _counter_to_dict(counter: Counter[str]) -> dict[str, int]:
    return dict(sorted(counter.items()))


def _compact_diag(diag: dict[str, Any]) -> dict[str, Any]:
    topic_turns = diag.get("topic_per_turn") or []
    emotion_turns = diag.get("emotion_per_turn") or []
    cosines = [float(row["cosine"]) for row in topic_turns if "cosine" in row]
    margins = [float(row["margin"]) for row in emotion_turns if "margin" in row]
    return {
        "trajectory_cache_hit": bool(diag.get("trajectory_cache_hit")),
        "topic_signature": diag.get("topic_signature", {}),
        "emotion_signature": diag.get("emotion_signature", {}),
        "topic_alignment": diag.get("topic_alignment", {}),
        "emotion_alignment": diag.get("emotion_alignment", {}),
        "topic_turn_count": len(topic_turns),
        "emotion_turn_count": len(emotion_turns),
        "min_topic_cosine": min(cosines) if cosines else None,
        "min_emotion_margin": min(margins) if margins else None,
        "low_confidence_emotion_turns": sum(
            1 for row in emotion_turns if bool(row.get("low_confidence"))
        ),
    }


def run_l3_validation(
    *,
    trajectories: list[dict[str, Any]],
    out_dir: Path,
    backend: str,
    sample_per_label: int,
    cache_dir: Path | None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = TaggerCache(disk_dir=cache_dir) if cache_dir is not None else TaggerCache()
    tags, diagnostics = tag_trajectories_with_diagnostics(
        trajectories,
        backend=backend,
        cache=cache,
    )

    tag_counts: dict[str, Counter[str]] = {dimension: Counter() for dimension in L3_DIMENSIONS}
    existing_counts: dict[str, Counter[str]] = {dimension: Counter() for dimension in L3_DIMENSIONS}
    changed_by_dimension: Counter[str] = Counter()
    samples: dict[str, dict[str, list[dict[str, Any]]]] = {
        dimension: {} for dimension in L3_DIMENSIONS
    }
    records: list[dict[str, Any]] = []

    audit_path = out_dir / "l3_validation_records.jsonl"
    with audit_path.open("w", encoding="utf-8") as audit_fh:
        for trajectory, tag, diag in zip(trajectories, tags, diagnostics, strict=True):
            rerun_tags = tag.model_dump()
            existing_tags = trajectory.get("l3_tags") or {}
            changed_dimensions = [
                dimension
                for dimension in L3_DIMENSIONS
                if existing_tags.get(dimension) is not None
                and existing_tags.get(dimension) != rerun_tags[dimension]
            ]
            for dimension in changed_dimensions:
                changed_by_dimension[dimension] += 1
            compact = _compact_diag(diag)
            row = {
                "task_id": trajectory.get("task_id"),
                "trajectory_id": trajectory.get("trajectory_id"),
                "existing_l3_tags": existing_tags,
                "rerun_l3_tags": rerun_tags,
                "changed_dimensions": changed_dimensions,
                "diagnostics": compact,
            }
            audit_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            records.append(row)

            for dimension in L3_DIMENSIONS:
                value = str(rerun_tags[dimension])
                tag_counts[dimension][value] += 1
                if existing_tags.get(dimension) is not None:
                    existing_counts[dimension][str(existing_tags[dimension])] += 1
                bucket = samples[dimension].setdefault(value, [])
                if len(bucket) < sample_per_label:
                    bucket.append(
                        {
                            "task_id": trajectory.get("task_id"),
                            "trajectory_id": trajectory.get("trajectory_id"),
                            "existing_value": existing_tags.get(dimension),
                            "rerun_value": value,
                            "changed": dimension in changed_dimensions,
                        }
                    )

    first_diag = diagnostics[0] if diagnostics else {}
    report = {
        "status": "passed",
        "record_count": len(trajectories),
        "backend": backend,
        "tag_counts": {k: _counter_to_dict(v) for k, v in tag_counts.items()},
        "existing_tag_counts": {k: _counter_to_dict(v) for k, v in existing_counts.items()},
        "changed_count": sum(1 for row in records if row["changed_dimensions"]),
        "changed_by_dimension": _counter_to_dict(changed_by_dimension),
        "topic_signature": first_diag.get("topic_signature", {}),
        "emotion_signature": first_diag.get("emotion_signature", {}),
        "sample_per_label": sample_per_label,
        "samples_by_dimension_label": samples,
        "audit_records_path": str(audit_path),
    }
    (out_dir / "l3_validation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "l3_validation_report.yaml").write_text(
        yaml.safe_dump(report, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return report


def main() -> int:
    args = _parser().parse_args()
    trajectories = _load_trajectories(args.step6_out_dir, limit=args.limit)
    if not trajectories:
        raise SystemExit(f"No trajectories found under {args.step6_out_dir}")
    report = run_l3_validation(
        trajectories=trajectories,
        out_dir=args.out_dir,
        backend=args.backend,
        sample_per_label=args.sample_per_label,
        cache_dir=args.cache_dir,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
