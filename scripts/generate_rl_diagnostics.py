"""T8: Generate RL diagnostic artifacts from Stream① + frozen_v2 thresholds.

Produces:
1. margin_distribution.json - per-hypothesis NLI score margin stats
2. reward_baseline.json - simulated R_disclosure on Stream① (post-rescan)
3. adj_call_rate_estimate.json - RL online judge cost estimate

Requires mDeBERTa local model for NLI scoring.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_LOCAL_PATH = "models/huggingface/MoritzLaurer__mDeBERTa-v3-base-mnli-xnli"

HYPOTHESES = [
    "P-01",
    "P-02",
    "P-03",
    "P-04",
    "P-05",
    "P-06",
    "P-07",
    "P-08",
    "P-09",
    "N1-01",
    "N1-02",
    "N1-03",
    "N1-04",
]


def _load_model(project_root: Path):
    model_path = project_root / MODEL_LOCAL_PATH
    print(f"Loading {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
    model.eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(device)
    print(f"  Device: {device}")
    return tokenizer, model, device


def _score_batch(tokenizer, model, device, premises: list[str], hypothesis: str) -> list[float]:
    """Score multiple premises against one hypothesis."""
    scores = []
    for premise in premises:
        inputs = tokenizer(
            premise,
            hypothesis,
            return_tensors="pt",
            truncation=True,
            max_length=512,
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        scores.append(probs[0].item())  # 0=entailment
    return scores


def _extract_assistant_messages(row: dict) -> list[str]:
    """Extract per-assistant-turn visible text (matching production verifier)."""
    messages = []
    turns = row.get("trajectory", {}).get("turns", [])
    for turn in turns:
        if turn.get("role") != "assistant":
            continue
        parsed = turn.get("parsed")
        if isinstance(parsed, dict):
            body = str(parsed.get("body", "")).strip()
            if body:
                messages.append(body)
        else:
            content = str(turn.get("content", "")).strip()
            if content:
                messages.append(content)
    return messages


def _load_stream1_passing(project_root: Path) -> list[dict]:
    """Load Stream① rows that pass frozen_v2 rescan."""
    # Try rc-4 stream1, fall back to rc-2
    stream1_dir = project_root / "phase2/releases/phase2_v1.0-rc2/stream1"
    if not stream1_dir.exists():
        stream1_dir = (project_root / "phase2/releases/phase2_v1.0-rc4/stream1").resolve()
    progress_file = (
        project_root / "phase2/releases/phase2_v1.0-rc4/diagnostics/rescan_progress.jsonl"
    )

    # Build set of dropped sample_ids
    dropped = set()
    with progress_file.open() as f:
        for line in f:
            entry = json.loads(line)
            if entry["old_passed"] and not entry["new_passed"]:
                dropped.add(entry["sample_id"])

    rows = []
    for jsonl_file in sorted(stream1_dir.glob("*.jsonl")):
        with jsonl_file.open() as f:
            for line in f:
                row = json.loads(line)
                sid = row.get("sample_id") or row.get("task", {}).get("task_id", "")
                if sid not in dropped:
                    rows.append(row)
    print(f"Loaded {len(rows)} passing rows (dropped {len(dropped)})")
    return rows


def _load_thresholds(project_root: Path) -> dict[str, float]:
    config_path = project_root / "phase2/verifier_config/nli_hypotheses.frozen_v2.yaml"
    data = json.loads(config_path.read_text())
    return data["nli_config"]["thresholds"]


def _load_hypothesis_texts(project_root: Path) -> dict[str, str]:
    config_path = project_root / "phase2/verifier_config/nli_hypotheses.frozen_v2.yaml"
    data = json.loads(config_path.read_text())
    return {h["id"]: h["text"] for h in data["hypotheses"]}


def _derived_hypotheses(row: dict) -> tuple[list[str], list[str]]:
    """Get derived P and N1 hypothesis IDs for a row."""
    l2 = row.get("task", {}).get("metadata", {}).get("verifier_results", {}).get("L2_nli", {})
    p_ids = l2.get("derived_p_hypothesis_ids", [])
    n1_ids = l2.get("derived_n1_hypothesis_ids", [])
    return p_ids, n1_ids


def generate_diagnostics(project_root: Path, sample_size: int | None = None):
    """Main entry: score all passing rows and produce diagnostic artifacts."""
    thresholds = _load_thresholds(project_root)
    hyp_texts = _load_hypothesis_texts(project_root)
    rows = _load_stream1_passing(project_root)

    if sample_size and sample_size < len(rows):
        import random

        random.seed(42)
        rows = random.sample(rows, sample_size)
        print(f"Sampled {sample_size} rows for diagnostics")

    tokenizer, model, device = _load_model(project_root)

    # Per-hypothesis score collection
    # scores_by_hyp[hyp_id] = {"hit": [scores...], "miss": [scores...], "all": [scores...]}
    scores_by_hyp: dict[str, dict[str, list[float]]] = {
        h: {"hit": [], "miss": [], "all": []} for h in HYPOTHESES
    }
    # Per-row R_disclosure simulation
    r_disclosure_values: list[float] = []
    rows_with_zero_disclosure: int = 0

    t0 = time.time()
    for i, row in enumerate(rows):
        messages = _extract_assistant_messages(row)
        if not messages:
            continue

        p_ids, _n1_ids = _derived_hypotheses(row)
        active_hyps = p_ids  # R_disclosure only counts P hypotheses

        if not active_hyps:
            continue

        # Score each message against each active hypothesis, take max
        hits = 0
        for hyp_id in active_hyps:
            if hyp_id not in hyp_texts:
                continue
            hyp_text = hyp_texts[hyp_id]
            threshold = thresholds.get(hyp_id, 0.5)

            # Max score across all assistant messages
            best_score = 0.0
            for msg in messages:
                inputs = tokenizer(
                    msg,
                    hyp_text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=512,
                ).to(device)
                with torch.no_grad():
                    outputs = model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0]
                score = probs[0].item()
                if score > best_score:
                    best_score = score

            margin = best_score - threshold
            is_hit = best_score >= threshold
            scores_by_hyp[hyp_id]["all"].append(best_score)
            if is_hit:
                scores_by_hyp[hyp_id]["hit"].append(margin)
                hits += 1
            else:
                scores_by_hyp[hyp_id]["miss"].append(margin)

        # R_disclosure for this row
        r_disc = hits / len(active_hyps) if active_hyps else 1.0
        r_disclosure_values.append(r_disc)
        if r_disc == 0.0:
            rows_with_zero_disclosure += 1

        if (i + 1) % 200 == 0:
            elapsed = time.time() - t0
            rate = (i + 1) / elapsed
            eta = (len(rows) - i - 1) / rate
            print(f"  [{i + 1}/{len(rows)}] {rate:.1f} rows/s, ETA {eta:.0f}s")

    elapsed = time.time() - t0
    print(
        f"\nScoring complete: {len(rows)} rows in {elapsed:.1f}s ({len(rows) / elapsed:.1f} rows/s)"
    )

    # === Build margin_distribution.json ===
    margin_dist = {}
    for hyp_id in HYPOTHESES:
        data = scores_by_hyp[hyp_id]
        all_scores = data["all"]
        if not all_scores:
            margin_dist[hyp_id] = {"n": 0, "note": "no samples"}
            continue
        hit_margins = data["hit"]
        miss_margins = data["miss"]
        margin_dist[hyp_id] = {
            "n": len(all_scores),
            "threshold": thresholds.get(hyp_id, 0),
            "score_stats": {
                "median": round(statistics.median(all_scores), 4),
                "mean": round(statistics.mean(all_scores), 4),
                "std": round(statistics.stdev(all_scores), 4) if len(all_scores) > 1 else 0,
                "p10": round(sorted(all_scores)[len(all_scores) // 10], 4),
                "p25": round(sorted(all_scores)[len(all_scores) // 4], 4),
                "p75": round(sorted(all_scores)[3 * len(all_scores) // 4], 4),
                "p90": round(sorted(all_scores)[9 * len(all_scores) // 10], 4),
            },
            "hit_count": len(hit_margins),
            "miss_count": len(miss_margins),
            "hit_rate": round(len(hit_margins) / len(all_scores), 4),
            "hit_margin_stats": _stats(hit_margins) if hit_margins else None,
            "miss_margin_stats": _stats(miss_margins) if miss_margins else None,
        }

    # === Build reward_baseline.json ===
    reward_baseline = {
        "total_rows_scored": len(r_disclosure_values),
        "r_disclosure_stats": _stats(r_disclosure_values) if r_disclosure_values else {},
        "rows_with_zero_disclosure": rows_with_zero_disclosure,
        "per_hypothesis_hit_rate": {
            h: round(len(scores_by_hyp[h]["hit"]) / max(1, len(scores_by_hyp[h]["all"])), 4)
            for h in HYPOTHESES
        },
    }

    # === Build adj_call_rate_estimate.json ===
    # From rescan_final_summary
    summary_path = (
        project_root / "phase2/releases/phase2_v1.0-rc4/diagnostics/rescan_final_summary.json"
    )
    summary = json.loads(summary_path.read_text())
    adj_stats = summary["adjudicator_stats"]

    # DeepSeek v4-flash pricing (per million tokens)
    # Input: 2 RMB/M (cache miss), 0.2 RMB/M (cache hit)
    # Output: 8 RMB/M
    avg_input_tokens_per_call = 600  # system prompt + premise + hypothesis
    avg_output_tokens_per_call = 50  # short judgment
    cache_hit_rate = 0.80  # estimated from our experience

    cost_per_call_rmb = (
        avg_input_tokens_per_call * (1 - cache_hit_rate) * 2.0 / 1_000_000
        + avg_input_tokens_per_call * cache_hit_rate * 0.2 / 1_000_000
        + avg_output_tokens_per_call * 8.0 / 1_000_000
    )

    adj_estimate = {
        "rescan_observed": {
            "total_adj_calls": adj_stats["total_calls"],
            "calls_per_row": round(adj_stats["total_calls"] / 4110, 4),
            "by_hypothesis": {
                k: v for k, v in adj_stats.items() if k.endswith("_calls") and k != "total_calls"
            },
        },
        "rl_online_estimate": {
            "calls_per_episode": round(adj_stats["total_calls"] / 4110, 4),
            "cost_per_call_rmb": round(cost_per_call_rmb, 6),
            "cost_per_episode_rmb": round(cost_per_call_rmb * adj_stats["total_calls"] / 4110, 6),
            "cost_per_1000_episodes_rmb": round(
                cost_per_call_rmb * adj_stats["total_calls"] / 4110 * 1000, 4
            ),
            "pricing_assumptions": {
                "model": "deepseek-v4-flash",
                "input_per_call_tokens": avg_input_tokens_per_call,
                "output_per_call_tokens": avg_output_tokens_per_call,
                "cache_hit_rate": cache_hit_rate,
                "input_price_rmb_per_m": 2.0,
                "input_cache_hit_price_rmb_per_m": 0.2,
                "output_price_rmb_per_m": 8.0,
            },
        },
        "tier_breakdown": {
            "tier1_nli_reliable": [
                "P-01",
                "P-03",
                "P-04",
                "P-06",
                "P-09",
                "N1-01",
                "N1-02",
                "N1-04",
            ],
            "tier2_nli_useful": ["P-02", "P-05", "P-08"],
            "tier3_hybrid_only": ["P-07", "N1-03"],
            "note": "Tier 1 rarely triggers adjudicator. Tier 2 triggers on margin cases. Tier 3 always triggers.",
        },
    }

    # Write outputs
    out_dir = project_root / "phase2/releases/phase2_v1.0-rc4/diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)

    (out_dir / "margin_distribution.json").write_text(
        json.dumps(margin_dist, ensure_ascii=False, indent=2) + "\n"
    )
    (out_dir / "reward_baseline.json").write_text(
        json.dumps(reward_baseline, ensure_ascii=False, indent=2) + "\n"
    )
    (out_dir / "adj_call_rate_estimate.json").write_text(
        json.dumps(adj_estimate, ensure_ascii=False, indent=2) + "\n"
    )

    print(f"\nDiagnostics written to {out_dir}/")
    print("  margin_distribution.json")
    print("  reward_baseline.json")
    print("  adj_call_rate_estimate.json")
    return margin_dist, reward_baseline, adj_estimate


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {}
    s = sorted(values)
    n = len(s)
    return {
        "n": n,
        "median": round(statistics.median(s), 4),
        "mean": round(statistics.mean(s), 4),
        "std": round(statistics.stdev(s), 4) if n > 1 else 0,
        "min": round(s[0], 4),
        "max": round(s[-1], 4),
        "p10": round(s[n // 10], 4) if n >= 10 else round(s[0], 4),
        "p25": round(s[n // 4], 4),
        "p75": round(s[3 * n // 4], 4),
        "p90": round(s[9 * n // 10], 4) if n >= 10 else round(s[-1], 4),
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path("."))
    parser.add_argument(
        "--sample-size", type=int, default=None, help="Score only N rows (for quick testing)"
    )
    args = parser.parse_args()
    generate_diagnostics(args.project_root, args.sample_size)
