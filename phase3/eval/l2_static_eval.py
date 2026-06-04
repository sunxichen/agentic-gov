"""B8 — L2 static next-action evaluation helpers."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from agentic_gov.schemas.trajectory import AssistantAction
from agentic_gov.verifier.format import ParseError, parse_analysis_action


def _parse(raw: str) -> AssistantAction | None:
    try:
        return parse_analysis_action(raw)[1]
    except ParseError:
        return None


def _field_f1(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    precision = len(a & b) / len(b)
    recall = len(a & b) / len(a)
    return 2 * precision * recall / (precision + recall) if precision + recall else 0.0


def evaluate_next_action_generation(
    *,
    gold_outputs: Iterable[Mapping[str, Any]],
    generated_outputs: Iterable[Mapping[str, Any]],
    manifest_rows: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Compare generated next assistant turns against gold next turns."""

    gold_by_id = {
        str(row.get("sample_id")): str(row.get("content") or row.get("assistant_output") or "")
        for row in gold_outputs
    }
    gen_by_id = {
        str(row.get("sample_id")): str(row.get("content") or row.get("assistant_output") or "")
        for row in generated_outputs
    }
    manifest = {str(row.get("sample_id")): row for row in manifest_rows}

    n = 0
    action_type_ok = 0
    call_api_n = 0
    tool_ok = 0
    args_exact = 0
    field_f1_sum = 0.0
    correctness: dict[str, bool] = {}
    generated_action_type: dict[str, str] = {}

    for sample_id, gold_raw in gold_by_id.items():
        if sample_id not in gen_by_id:
            continue
        n += 1
        gold = _parse(gold_raw)
        gen = _parse(gen_by_id[sample_id])
        if gold is None or gen is None:
            correctness[sample_id] = False
            continue
        generated_action_type[sample_id] = gen.action_type
        action_match = gold.action_type == gen.action_type
        action_type_ok += int(action_match)
        correct = action_match
        if gold.action_type == "Call_API":
            call_api_n += 1
            tool_match = gold.tool_name == gen.tool_name
            args_match = (gold.tool_args or {}) == (gen.tool_args or {})
            tool_ok += int(tool_match)
            args_exact += int(args_match)
            field_f1_sum += _field_f1(set(gold.tool_args or {}), set(gen.tool_args or {}))
            correct = correct and tool_match and args_match
        correctness[sample_id] = correct

    pair_metrics = _pair_metrics(manifest.values(), correctness, generated_action_type)
    return {
        "next_action_generation": {
            "n_evaluated": n,
            "action_type_accuracy": action_type_ok / n if n else 0.0,
            "tool_name_accuracy": tool_ok / call_api_n if call_api_n else 0.0,
            "tool_args_exact_match": args_exact / call_api_n if call_api_n else 0.0,
            "tool_args_field_f1": field_f1_sum / call_api_n if call_api_n else 0.0,
            # Semantic NLI-backed recalls are intentionally supplied by the
            # verifier stack; this helper keeps the exact-match core reusable.
            "ask_user_semantic_recall": None,
            "finish_disclosure_recall": None,
        },
        "pair_conditioned": pair_metrics,
    }


def _pair_metrics(
    manifest_rows: Iterable[Mapping[str, Any]],
    correctness: Mapping[str, bool],
    generated_action_type: Mapping[str, str],
) -> dict[str, float]:
    pairs: dict[str, list[str]] = defaultdict(list)
    naturalized: dict[str, list[str]] = defaultdict(list)
    for row in manifest_rows:
        sid = str(row.get("sample_id"))
        turn_suffix = ""
        if row.get("assistant_turn_index") is not None:
            turn_suffix = f"::turn_{row.get('assistant_turn_index')}"
        pair_id = row.get("pair_id")
        if isinstance(pair_id, str) and pair_id:
            pairs[f"{pair_id}{turn_suffix}"].append(sid)
        canonical = row.get("naturalization_of")
        if isinstance(canonical, str) and canonical:
            naturalized[f"{canonical}{turn_suffix}"].append(sid)

    complete_pairs = [sids for sids in pairs.values() if len(sids) == 2]
    divergent = sum(
        1
        for a, b in complete_pairs
        if generated_action_type.get(a) != generated_action_type.get(b)
    )
    both_correct = sum(1 for a, b in complete_pairs if correctness.get(a) and correctness.get(b))
    either_correct = sum(1 for a, b in complete_pairs if correctness.get(a) or correctness.get(b))

    nat_total = 0
    nat_consistent = 0
    for canonical_pair_id, nat_sids in naturalized.items():
        canonical_sids = pairs.get(canonical_pair_id, [])
        for nat_sid in nat_sids:
            for canonical_sid in canonical_sids:
                if generated_action_type.get(nat_sid) is None:
                    continue
                nat_total += 1
                nat_consistent += int(
                    generated_action_type.get(nat_sid) == generated_action_type.get(canonical_sid)
                )
    return {
        "pair_divergence_rate": divergent / len(complete_pairs) if complete_pairs else 0.0,
        "pair_correctness_alignment": both_correct / either_correct if either_correct else 0.0,
        "naturalized_consistency": nat_consistent / nat_total if nat_total else 0.0,
    }


def summarize_replay_logprob(
    rows: Iterable[Mapping[str, Any]],
    *,
    manifest_rows: Iterable[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Aggregate precomputed teacher-forcing NLL rows by manifest buckets."""

    manifest = {str(row.get("sample_id")): row for row in manifest_rows}
    buckets: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    all_nll: list[float] = []
    for row in rows:
        sample_id = str(row.get("sample_id"))
        nll = row.get("nll")
        if not isinstance(nll, int | float):
            continue
        all_nll.append(float(nll))
        meta = manifest.get(sample_id, {})
        for key in ("source_file", "task_type", "persona_subgroup"):
            buckets[key][str(meta.get(key) or "<unknown>")].append(float(nll))
    return {
        "replay_logprob_eval": {
            "mean_nll": sum(all_nll) / len(all_nll) if all_nll else 0.0,
            "by_bucket": {
                dim: {k: sum(v) / len(v) for k, v in values.items()}
                for dim, values in buckets.items()
            },
        }
    }


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Phase 3 L2 next-action eval.")
    parser.add_argument("--gold", required=True)
    parser.add_argument("--generated", required=True)
    parser.add_argument("--manifest")
    parser.add_argument("--out")
    args = parser.parse_args()
    report = evaluate_next_action_generation(
        gold_outputs=_read_jsonl(Path(args.gold)),
        generated_outputs=_read_jsonl(Path(args.generated)),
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
