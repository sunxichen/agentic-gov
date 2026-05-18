#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_gov.adversarial_seed_generator import build_adversarial_seed  # noqa: E402
from agentic_gov.l3_tagger import classifier_backend_versions, tag_tasks  # noqa: E402
from agentic_gov.schemas.task import L3TagsMeta  # noqa: E402

L3_KEYS = (
    "turn_count_bucket",
    "info_release_pattern",
    "topic_drift",
    "correction_pattern",
    "emotional_arc",
    "utterance_length_profile",
)


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _extract_crash_task_ids(run02_report: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for rec in run02_report.get("summary_records", []):
        err = rec.get("verifier_error") or ""
        if "NoneType' object is not subscriptable" in err:
            out.append(rec["task_id"])
    return out


def _format_fail_reason(rec: dict[str, Any]) -> str:
    layer = rec.get("verifier_failed_stage")
    if layer == "L1_sandbox":
        reasons = rec.get("L1_fail_reasons") or []
        return ",".join(reasons) if reasons else "L1_failed"
    if layer == "L2_nli":
        n1_hits = rec.get("L2_n1_hit_ids") or []
        p_miss = rec.get("L2_p_miss_ids") or []
        bits: list[str] = []
        if n1_hits:
            bits.append("n1_hit:" + ",".join(n1_hits))
        if p_miss:
            bits.append("p_miss:" + ",".join(p_miss))
        return "; ".join(bits) if bits else "L2_failed"
    if layer == "L4_rpcr":
        leaks = rec.get("L4_leaked_field_paths") or []
        return "rpcr_leak:" + ",".join(leaks) if leaks else "rpcr_failed"
    if layer:
        return layer
    return "passed"


def _build_replay_breakdown(
    crash_task_ids: list[str],
    replay_report: dict[str, Any],
    out_dir: Path,
) -> None:
    replay_by_task = {r["task_id"]: r for r in replay_report.get("summary_records", [])}
    rows: list[dict[str, Any]] = []
    for task_id in crash_task_ids:
        rec = replay_by_task[task_id]
        ls = rec.get("layer_status") or {}
        rows.append(
            {
                "task_id": task_id,
                "L0": ls.get("L0_format", "not_run"),
                "L1": ls.get("L1_sandbox", "not_run"),
                "L2": ls.get("L2_nli", "not_run"),
                "L3": ls.get("L3_entity", "not_run"),
                "L4": ls.get("L4_rpcr", "not_run"),
                "L5": ls.get("L5_judge", "not_run"),
                "fail_reason": _format_fail_reason(rec),
            }
        )
    _write_json(out_dir / "step02_replay_adversarial_breakdown.json", rows)

    lines = [
        "# Step 2 Replay - Original Crash Adversarial Breakdown",
        "",
        "L2 is stubbed, but in this setup the stub returns score=0.85 for all hypotheses;",
        "any derived N1 with threshold 0.75 is therefore a deterministic hit, so L2 can fail.",
        "",
        "| task_id | L0 | L1 | L2 | L3 | L4 | L5 | fail_reason |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            "| {task_id} | {L0} | {L1} | {L2} | {L3} | {L4} | {L5} | {fail_reason} |".format(**row)
        )
    (out_dir / "step02_replay_adversarial_breakdown.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


def _rebuild_adv_tasks(crash_task_ids: list[str], out_dir: Path) -> None:
    os.environ.setdefault("AGENTIC_GOV_OPENING_MODE", "offline_test")
    os.environ.setdefault("AGENTIC_GOV_U9_BACKEND", "rules_v1")
    out_tasks = out_dir / "tasks"
    out_tasks.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    risk: list[str] = []

    for task_id in crash_task_ids:
        m = re.fullmatch(r"adv_([a-z_]+)_(\d{3})", task_id)
        if not m:
            records.append({"task_id": task_id, "status": "parse_task_id_failed"})
            continue
        flag = m.group(1)
        index = int(m.group(2))
        try:
            rebuilt = build_adversarial_seed(flag, index=index, rng=random.Random(2026 + index))
            tags = tag_tasks([rebuilt.model_dump(mode="json")], backend="rules_v1")[0]
            tags_dump = tags.model_dump()
            rebuilt.metadata.l3_tags = tags
            rebuilt.metadata.l3_tags_meta = L3TagsMeta.model_validate(
                classifier_backend_versions(backend="rules_v1")
            )
            missing = [k for k in L3_KEYS if not tags_dump.get(k)]
            payload = rebuilt.model_dump(mode="json")
            _write_json(out_tasks / f"{task_id}.json", payload)
            records.append(
                {
                    "task_id": task_id,
                    "status": "ok",
                    "adversarial_flag": flag,
                    "index": index,
                    "l3_tags_non_null": rebuilt.metadata.l3_tags is not None,
                    "l3_tags_keys": sorted(tags_dump.keys()),
                    "missing_required_keys": missing,
                    "output_task_path": str(out_tasks / f"{task_id}.json"),
                }
            )
        except Exception as exc:
            records.append({"task_id": task_id, "status": "failed", "error": repr(exc)})
            risk.append(f"{task_id}: rebuild_failed ({exc!r})")

    report = {
        "count": len(crash_task_ids),
        "success_count": sum(1 for r in records if r["status"] == "ok"),
        "records": records,
        "risk": risk,
        "note": (
            "task-only rebuild covers U8/U6 + l3 backfill on rebuilt task payloads; "
            "it does not prove parity with historical run_02 task randomness."
        ),
    }
    _write_json(out_dir / "rebuild_adv_tasks_report.json", report)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--followup-dir", type=Path, required=True)
    args = parser.parse_args()

    run02_report = _load_json(args.run_dir / "report.json")
    replay_report = _load_json(
        args.followup_dir / "verifier_replay" / "verifier_replay_report.json"
    )
    crash_task_ids = _extract_crash_task_ids(run02_report)
    _build_replay_breakdown(crash_task_ids, replay_report, args.followup_dir)
    _rebuild_adv_tasks(crash_task_ids, args.followup_dir / "rebuild_adv_tasks")
    print(f"processed crash task count={len(crash_task_ids)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
