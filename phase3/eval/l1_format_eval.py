"""B7 — L1 format compliance evaluation.

Pure-CPU evaluator over generated assistant turns.  It deliberately imports
the shared parser from :mod:`agentic_gov.verifier.format`; no local parser or
action regex is introduced here.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from agentic_gov.verifier.format import ParseError, parse_analysis_action


def _taxonomy(exc: ParseError) -> str:
    msg = str(exc)
    if "missing <analysis>" in msg:
        return "missing_analysis_block"
    if "missing <action" in msg:
        return "missing_action_block"
    if "not valid JSON" in msg:
        return "call_api_args_not_json"
    if "duplicate attribute" in msg:
        return "duplicate_action_attribute"
    if "stray non-<args>/<message>" in msg:
        return "stray_text_in_call_api_body"
    if "stray text outside" in msg:
        return "stray_text_outside_envelope"
    return "other_parse_error"


def _rate(ok: int, total: int) -> float:
    return ok / total if total else 0.0


def evaluate_l1_format(
    assistant_outputs: Iterable[Mapping[str, Any]],
    *,
    manifest_rows: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Return the Phase 3 L1 report for generated assistant outputs.

    ``assistant_outputs`` rows must carry ``sample_id`` and either ``content``
    or ``assistant_output``.  Manifest rows are optional and joined by
    ``sample_id`` for by-persona / by-task breakdowns.
    """

    manifest = {str(row.get("sample_id")): row for row in manifest_rows}
    total = 0
    compliant = 0
    by_action_total: Counter[str] = Counter()
    by_action_ok: Counter[str] = Counter()
    parse_errors: Counter[str] = Counter()
    by_persona_total: Counter[str] = Counter()
    by_persona_ok: Counter[str] = Counter()
    by_task_total: Counter[str] = Counter()
    by_task_ok: Counter[str] = Counter()

    for row in assistant_outputs:
        total += 1
        sample_id = str(row.get("sample_id"))
        raw = str(row.get("content") or row.get("assistant_output") or "")
        meta = manifest.get(sample_id, {})
        persona = str(meta.get("persona_subgroup") or "<unknown>")
        task_type = str(meta.get("task_type") or "<unknown>")
        by_persona_total[persona] += 1
        by_task_total[task_type] += 1
        try:
            _, action = parse_analysis_action(raw)
        except ParseError as exc:
            parse_errors[_taxonomy(exc)] += 1
            continue
        compliant += 1
        by_persona_ok[persona] += 1
        by_task_ok[task_type] += 1
        by_action_total[action.action_type] += 1
        by_action_ok[action.action_type] += 1

    by_action_type = {
        action_type: {
            "count": by_action_total[action_type],
            "compliant": _rate(by_action_ok[action_type], by_action_total[action_type]),
        }
        for action_type in sorted(by_action_total)
    }
    return {
        "format_compliance_rate": _rate(compliant, total),
        "n_evaluated": total,
        "by_action_type": by_action_type,
        "parse_error_taxonomy": dict(sorted(parse_errors.items())),
        "by_persona_subgroup": {
            key: _rate(by_persona_ok[key], by_persona_total[key])
            for key in sorted(by_persona_total)
        },
        "by_task_type": {
            key: _rate(by_task_ok[key], by_task_total[key])
            for key in sorted(by_task_total)
        },
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Phase 3 L1 format eval.")
    parser.add_argument("--outputs", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--out")
    args = parser.parse_args()

    report = evaluate_l1_format(
        _read_jsonl(Path(args.outputs)),
        manifest_rows=_read_jsonl(Path(args.manifest)) if args.manifest else (),
    )
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
